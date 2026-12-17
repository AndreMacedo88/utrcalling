import os
import shutil
import tempfile
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from utrcalling.core import storage


class TestStorageBase(unittest.TestCase):
    """Base class that creates and cleans up a temp directory."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmpdir)


class TestStoreReadMappingsSingle(TestStorageBase):
    def test_creates_parquet_file(self):
        df = pd.DataFrame(
            {
                "utr_name": pd.Categorical(["UTR1", "UTR2"]),
                "observation_id": pd.Categorical(["CELL1", "CELL2"]),
                "utr_size": np.array([100, 200], dtype=np.int32),
            }
        )
        storage.store_read_mappings_single(df, directory=self.tmpdir)
        expected_path = self.tmpdir / "UTR_sizes_counts.parquet"
        self.assertTrue(expected_path.exists())
        loaded = pd.read_parquet(expected_path)
        self.assertEqual(len(loaded), 2)


class TestStoreReadMappingsMulti(TestStorageBase):
    def test_creates_per_sample_parquets(self):
        dfs = [
            pd.DataFrame(
                {
                    "utr_name": pd.Categorical(["UTR1"]),
                    "observation_id": pd.Categorical(["CELL1"]),
                    "utr_size": np.array([100], dtype=np.int32),
                }
            ),
            pd.DataFrame(
                {
                    "utr_name": pd.Categorical(["UTR2"]),
                    "observation_id": pd.Categorical(["CELL2"]),
                    "utr_size": np.array([200], dtype=np.int32),
                }
            ),
        ]
        storage.store_read_mappings_multi(dfs, directory=self.tmpdir)
        self.assertTrue((self.tmpdir / "UTR_sizes_counts_1.parquet").exists())
        self.assertTrue((self.tmpdir / "UTR_sizes_counts_2.parquet").exists())


class TestStoreMergedCounts(TestStorageBase):
    def test_creates_merged_parquet(self):
        df = pd.DataFrame(
            {
                "utr_name": pd.Categorical(["UTR1"]),
                "observation_id": pd.Categorical(["CELL1"]),
                "utr_size": np.array([100], dtype=np.int32),
            }
        )
        storage.store_merged_counts(df, merge_method="intersection", directory=self.tmpdir)
        expected = self.tmpdir / "UTR_sizes_counts_merged_intersection.parquet"
        self.assertTrue(expected.exists())


class TestStorePeakCallingResults(TestStorageBase):
    def test_creates_all_output_files(self):
        matrix = csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.int32))
        var = pd.DataFrame({"utr_size": [100, 200]}, index=["UTR1-100", "UTR2-200"])
        obs = pd.DataFrame({"batch": ["A", "B"]}, index=["CELL1", "CELL2"])
        ref = pd.DataFrame(
            {
                "chrom": ["1", "1"],
                "start": [100, 200],
                "end": [200, 300],
            },
            index=pd.Index(["UTR1", "UTR2"], name="utr_name"),
        )

        storage.store_peak_calling_results(
            matrix,
            var,
            obs,
            ref,
            merge_method="union",
            directory=self.tmpdir,
        )
        self.assertTrue((self.tmpdir / "peaks_count_matrix_union.npz").exists())
        self.assertTrue((self.tmpdir / "peaks_var_union.parquet").exists())
        self.assertTrue((self.tmpdir / "peaks_obs_union.parquet").exists())
        self.assertTrue((self.tmpdir / "UTR_reference_subset_union.parquet").exists())


class TestStorePeakCallingResultsCsvFallback(TestStorageBase):
    """A table that parquet cannot store, e.g. a column mixing numbers and text, goes to CSV."""

    def test_mixed_type_column_is_written_as_csv(self):
        matrix = csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.int32))
        var = pd.DataFrame({"utr_size": [100, 200]}, index=["A_1-100", "A_2-200"])
        obs = pd.DataFrame({"batch": [1, "b2"]}, index=["CELL1", "CELL2"])
        ref = pd.DataFrame({"chrom": ["1"]}, index=pd.Index(["UTR1"], name="utr_name"))
        with self.assertLogs("utrcalling", level="WARNING") as logs:
            storage.store_peak_calling_results(
                matrix, var, obs, ref, merge_method="union", directory=self.tmpdir
            )
        written = sorted(path.name for path in self.tmpdir.iterdir())
        self.assertListEqual(
            written,
            [
                "UTR_reference_subset_union.parquet",
                "peaks_count_matrix_union.npz",
                "peaks_obs_union.csv",
                "peaks_var_union.parquet",
            ],
        )
        self.assertIn("peaks_obs_union", logs.output[0])
        stored = pd.read_csv(self.tmpdir / "peaks_obs_union.csv", index_col=0)
        self.assertListEqual(stored.batch.astype(str).tolist(), ["1", "b2"])


class TestWriteAnndata(TestStorageBase):
    """run and call-peaks write their h5ad files through storage.write_anndata."""

    def test_columns_mixing_numbers_and_text_are_written_as_text(self):
        obs = pd.DataFrame({"Sample_Name": [1, "b2"], "age": [3, 4]}, index=["c1", "c2"])
        var = pd.DataFrame({"chrom": [1, "X"], "utr_size": [10, 20]}, index=["s1", "s2"])
        adata = ad.AnnData(np.ones((2, 2)), obs=obs, var=var)
        path = self.tmpdir / "out.h5ad"
        with self.assertLogs("utrcalling", level="WARNING") as logs:
            storage.write_anndata(adata, path)
        written = ad.read_h5ad(path)
        self.assertListEqual(written.obs.Sample_Name.astype(str).tolist(), ["1", "b2"])
        self.assertListEqual(written.var.chrom.astype(str).tolist(), ["1", "X"])
        self.assertListEqual(written.obs.age.tolist(), [3, 4])  # untouched
        self.assertEqual(len(logs.output), 2)

    def test_a_column_that_cannot_be_written_fails_the_write(self):
        # It used to log an error and return, so the command exited without output.
        obs = pd.DataFrame({"info": [{"a": 1}, {"b": 2}]}, index=["c1", "c2"])
        adata = ad.AnnData(np.ones((2, 2)), obs=obs)
        path = self.tmpdir / "out.h5ad"
        with self.assertRaises(TypeError):
            storage.write_anndata(adata, path)


class TestWriteTable(TestStorageBase):
    """Tables are tab-separated, with the index first and missing values empty."""

    def test_round_trip(self):
        table = pd.DataFrame(
            {"molecules": [5, 3], "pas_distance": pd.array([14, None], dtype="Int64")},
            index=pd.Index(["A_1-40", "B_1-50"], name="site"),
        )
        path = self.tmpdir / "table.tsv"
        storage.write_table(table, path)
        with path.open() as written:
            self.assertListEqual(
                written.read().splitlines(),
                ["site\tmolecules\tpas_distance", "A_1-40\t5\t14", "B_1-50\t3\t"],
            )
        read = pd.read_csv(path, sep="\t", index_col="site", dtype={"pas_distance": "Int64"})
        pd.testing.assert_frame_equal(read, table)


if __name__ == "__main__":
    unittest.main(exit=False, verbosity=2)


class TestOutputFolders(TestStorageBase):
    """Outputs go into folders that do not exist yet: they are made (6.3.0).

    Before, `run -o results/counts.h5ad` without results/ failed at the end,
    after all the mapping.
    """

    def test_output_path_makes_the_folders(self):
        path = storage.output_path(Path(self.tmpdir) / "a" / "b" / "out.tsv")
        self.assertTrue(path.parent.is_dir())
        self.assertEqual(path, Path(self.tmpdir) / "a" / "b" / "out.tsv")
        self.assertEqual(storage.output_path(path), path)  # folders already there

    def test_every_writer_makes_its_folder(self):
        base = Path(self.tmpdir)
        storage.write_anndata(ad.AnnData(np.ones((2, 2))), str(base / "h5ad" / "m.h5ad"))
        storage.write_table(pd.DataFrame({"x": [1]}), str(base / "tsv" / "t.tsv"))
        storage.write_fasta([("site", "ACGT")], str(base / "fasta" / "s.fa"))
        self.assertEqual(ad.read_h5ad(base / "h5ad" / "m.h5ad").shape, (2, 2))
        self.assertEqual(pd.read_csv(base / "tsv" / "t.tsv", sep="\t").x.tolist(), [1])
        self.assertEqual((base / "fasta" / "s.fa").read_text(), ">site\nACGT\n")
