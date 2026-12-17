import os
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from utrcalling.core import helpers
from utrcalling.core.helpers import (
    check_if_path_and_open,
    ensure_mapped_reads_dtypes,
    load_annotations,
    shutdown_joblib_pool,
    to_string,
)


class TestToString(unittest.TestCase):
    def test_bytes_to_str(self):
        self.assertEqual(to_string(b"ACGT"), "ACGT")

    def test_empty_bytes(self):
        self.assertEqual(to_string(b""), "")

    def test_long_sequence(self):
        seq = b"ACGTACGTACGTACGT"
        self.assertEqual(to_string(seq), "ACGTACGTACGTACGT")


class TestCheckIfPathAndOpen(unittest.TestCase):
    def test_pass_through_dataframe(self):
        df = pd.DataFrame({"a": [1, 2]})
        result = check_if_path_and_open(df)
        pd.testing.assert_frame_equal(result, df)

    def test_pass_through_none(self):
        result = check_if_path_and_open(None)
        self.assertIsNone(result)

    def test_load_csv(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("col1,col2\n1,2\n3,4\n")
            tmp_path = f.name
        try:
            result = check_if_path_and_open(tmp_path, method="csv")
            self.assertIsInstance(result, pd.DataFrame)
            self.assertEqual(len(result), 2)
            self.assertListEqual(list(result.columns), ["col1", "col2"])
        finally:
            Path(tmp_path).unlink()

    def test_load_parquet(self):
        df = pd.DataFrame({"x": [10, 20]})
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
            tmp_path = f.name
        df.to_parquet(tmp_path)
        try:
            result = check_if_path_and_open(tmp_path, method="parquet")
            pd.testing.assert_frame_equal(result, df)
        finally:
            Path(tmp_path).unlink()

    def test_load_pickles(self):
        df = pd.DataFrame({"x": [10, 20]})
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "data.pkl"
            df.to_pickle(path)
            for method in ("pickle", "pickle_pandas"):
                with self.subTest(method=method):
                    pd.testing.assert_frame_equal(check_if_path_and_open(path, method), df)

    def test_unsupported_method_raises(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            tmp_path = f.name
        try:
            with self.assertRaises(RuntimeError):
                check_if_path_and_open(tmp_path, method="xml")
        finally:
            Path(tmp_path).unlink()


class TestLoadAnnotations(unittest.TestCase):
    """The UTR reference that call-peaks reads: parquet, or pickle from older versions."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir)
        self.reference = pd.DataFrame(
            {"chrom": ["1", "2"], "start": [100, 500], "end": [200, 900]},
            index=pd.Index(["UTR1", "UTR2"], name="utr_name"),
        )

    def test_parquet_and_pickle_give_the_same_reference(self):
        for suffix, write in ((".parquet", "to_parquet"), (".pkl", "to_pickle")):
            with self.subTest(suffix=suffix):
                path = Path(self.tmpdir) / f"reference{suffix}"
                getattr(self.reference, write)(path)
                pd.testing.assert_frame_equal(load_annotations(path), self.reference)

    def test_other_files_are_refused_with_a_hint(self):
        # A BED file used to load as a BedTool, which call-peaks then crashed on.
        with self.assertRaisesRegex(
            ValueError, "not a UTR reference .*utr_reference_regions.parquet"
        ):
            load_annotations(Path(self.tmpdir) / "utrs_unmerged.bed")


class TestShutdownJoblibPool(unittest.TestCase):
    def test_idempotent_when_no_pool_exists(self):
        """Calling before any Parallel block ran must not raise."""
        # Force teardown of any pool from earlier tests, then call again.
        shutdown_joblib_pool()
        shutdown_joblib_pool()  # second call must also be a no-op

    def test_releases_pool_after_parallel_run(self):
        """After a Parallel block creates the loky pool, shutdown should
        terminate the worker processes so RAM/file descriptors return to
        the OS instead of being held by the reusable executor."""
        import joblib
        from joblib.externals.loky import get_reusable_executor

        # Run a tiny parallel block to ensure the executor exists and has
        # spawned at least one worker.
        joblib.Parallel(n_jobs=2, backend="loky")(
            joblib.delayed(lambda x: x * x)(i) for i in range(4)
        )
        executor_before = get_reusable_executor()
        self.assertIsNotNone(executor_before)

        shutdown_joblib_pool()
        # After shutdown, get_reusable_executor() returns either a fresh
        # executor or the old one in a shut state. The contract we care
        # about is that submitting work to the prior executor fails, with the
        # RuntimeError that concurrent.futures raises for a shut-down executor.
        with self.assertRaises(RuntimeError):
            executor_before.submit(lambda: 1).result(timeout=2)

    def test_other_backends_are_left_alone(self):
        with (
            mock.patch.object(helpers, "JOBLIB_DEFAULT_BACKEND", "threading"),
            mock.patch("joblib.externals.loky.get_reusable_executor") as get_executor,
        ):
            shutdown_joblib_pool()
        get_executor.assert_not_called()

    def test_a_failing_shutdown_is_logged_not_raised(self):
        # Cleanup must not hide the result of the parallel block it follows.
        executor = mock.Mock()
        executor.shutdown.side_effect = OSError("worker already gone")
        with (
            mock.patch("joblib.externals.loky.get_reusable_executor", return_value=executor),
            self.assertLogs("utrcalling", level="DEBUG") as logs,
        ):
            shutdown_joblib_pool()
        self.assertIn("worker already gone", logs.output[0])


class TestResolveNJobs(unittest.TestCase):
    """A positive worker count is used as given; anything else means all cores but one."""

    def test_a_positive_count_is_used_as_given(self):
        self.assertEqual(helpers.resolve_n_jobs(3), 3)

    def test_the_default_zero_and_negative_counts_use_all_cores_but_one(self):
        with mock.patch.object(helpers.os, "sched_getaffinity", return_value=set(range(8))):
            for n_jobs in (None, 0, -1, -2):
                with self.subTest(n_jobs=n_jobs):
                    self.assertEqual(helpers.resolve_n_jobs(n_jobs), 7)

    def test_a_single_core_still_gets_one_worker(self):
        with mock.patch.object(helpers.os, "sched_getaffinity", return_value={0}):
            self.assertEqual(helpers.resolve_n_jobs(0), 1)

    def test_all_cores_of_the_machine_where_the_system_cannot_limit_them(self):
        # macOS has no sched_getaffinity: calling it used to fail every run there.
        macos = types.SimpleNamespace(cpu_count=lambda: 10)
        with mock.patch.object(helpers, "os", macos):
            self.assertEqual(helpers.resolve_n_jobs(None), 9)


class TestEnsureMappedReadsDtypes(unittest.TestCase):
    """Mapped reads get categorical names and int32 sizes, whatever they came with."""

    def test_converts_to_the_canonical_dtypes(self):
        df = pd.DataFrame(
            {"utr_name": ["U1", "U2"], "observation_id": ["c1", "c1"], "utr_size": [5, 7]}
        )
        result = ensure_mapped_reads_dtypes(df)
        self.assertIsInstance(result.utr_name.dtype, pd.CategoricalDtype)
        self.assertIsInstance(result.observation_id.dtype, pd.CategoricalDtype)
        self.assertEqual(result.utr_size.dtype, np.int32)
        self.assertListEqual(result.utr_size.tolist(), [5, 7])

    def test_canonical_columns_are_kept_as_they_are(self):
        names = pd.Categorical(["U1", "U2"], categories=["U2", "U1", "U3"])
        df = pd.DataFrame(
            {
                "utr_name": names,
                "observation_id": pd.Categorical(["c1", "c1"]),
                "utr_size": np.array([5, 7], dtype=np.int32),
            }
        )
        result = ensure_mapped_reads_dtypes(df)
        # Not rebuilt: the category order (and unused categories) survive.
        self.assertListEqual(list(result.utr_name.cat.categories), ["U2", "U1", "U3"])


if __name__ == "__main__":
    unittest.main(exit=False, verbosity=2)
