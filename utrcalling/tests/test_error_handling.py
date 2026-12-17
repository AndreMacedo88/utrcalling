"""Error handling and negative tests — verify graceful failures for invalid inputs."""

import contextlib
import errno
import gzip
import io
import logging
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from utrcalling import runtime
from utrcalling.core import protocol, utr_mapping, utr_reference
from utrcalling.core.errors import InputError, SettingsError, ToolError

os.chdir(str(Path(__file__).resolve().parents[0]))


class TestInvalidProtocol(unittest.TestCase):
    """Test that invalid protocol/version combinations raise errors."""

    def test_unsupported_platform(self):
        with self.assertRaises(NotImplementedError):
            protocol.create(platform="unsupported", version=1)

    def test_unsupported_10x_version(self):
        with self.assertRaises(NotImplementedError):
            protocol.create(platform="10x", version=99)

    def test_unsupported_smartseq_version(self):
        with self.assertRaises(NotImplementedError):
            protocol.create(platform="smartseq", version=1)

    def test_unsupported_capseq_version(self):
        with self.assertRaises(NotImplementedError):
            protocol.create(platform="smart-seq_cap", version=1)

    def test_unsupported_5prime10x_version(self):
        with self.assertRaises(NotImplementedError):
            protocol.create(platform="5prime10x", version=99)

    def test_invalid_merge_method(self):
        annotations = pd.DataFrame({"sample": ["test"]})
        with self.assertRaises(ValueError):
            protocol.create(
                platform="10x",
                version=3,
                merge_method="invalid_method",
                annotations=annotations,
            )

    def test_invalid_label_batches_string(self):
        annotations = pd.DataFrame({"sample": ["test"]})
        with self.assertRaises(ValueError):
            protocol.create(
                platform="10x",
                version=3,
                label_batches="maybe",
                annotations=annotations,
            )


class TestEmptyDataFrames(unittest.TestCase):
    """Test behavior with empty DataFrames."""

    def test_generate_utr_name_wrong_type(self):
        with self.assertRaises(TypeError):
            utr_reference.generate_utr_name("not_a_dataframe")

    def test_generate_utr_intervals_empty(self):
        empty = pd.DataFrame(
            columns=["chrom", "start", "end", "strand"],
        )
        empty.index.name = "utr_name"
        result = utr_mapping.generate_utr_intervals(empty)
        self.assertEqual(len(result), 0)

    def test_subset_reference_empty_reads(self):
        ref = pd.DataFrame(
            {"chrom": ["1"], "start": [100], "end": [200]},
            index=pd.Index(["UTR1"], name="utr_name"),
        )
        empty_reads = pd.DataFrame({"utr_name": pd.Categorical([])})
        result = utr_reference.subset_reference_data(empty_reads, ref)
        self.assertEqual(len(result), 0)

    def test_deduplicate_reads_empty(self):
        result = utr_mapping.deduplicate_reads(read_umis=[], read_info=[[], []])
        self.assertListEqual(result, [[], []])


class TestAnnotationValidation(unittest.TestCase):
    """Test annotation column detection edge cases."""

    def test_multiple_barcode_columns_raises(self):
        annotations = pd.DataFrame(
            {
                "CellBarcode": ["AAAA"],
                "Sample_Barcode": ["BBBB"],
            }
        )
        with self.assertRaises(ValueError):
            protocol.create(
                platform="10x",
                version=3,
                annotations=annotations,
            )

    def test_multiple_batch_columns_raises(self):
        annotations = pd.DataFrame(
            {
                "batch_1": [1],
                "batch_2": [2],
            }
        )
        with self.assertRaises(ValueError):
            protocol.create(
                platform="10x",
                version=3,
                annotations=annotations,
            )


TEST_DATA = Path(__file__).resolve().parent / "test_data"
GTF = TEST_DATA / "test_mus_musculus_GRCm38_102.gtf.gz"
BAM = TEST_DATA / "test_UTRoldNSCgenome_bwt2_102_sort.bam"
ANNOTATIONS = TEST_DATA / "vivo_anno.csv"
# The 10x v2 settings of the test data, quietly.
QUIET_10X = ["-p", "10x", "-v", "2", "--no-log-file", "-l", "error", "--cores", "1"]


def clean_error(*args):
    """Run `utrcalling <args>` in this process: its exit code and error message, on one line."""
    stderr = io.StringIO()
    with (
        mock.patch.object(sys, "argv", ["utrcalling", *map(str, args)]),
        mock.patch.dict(os.environ, {"COLUMNS": "1000"}),  # paths on one line
        contextlib.redirect_stderr(stderr),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        try:
            runtime.main()
        except SystemExit as stop:
            return stop.code, " ".join(stderr.getvalue().replace("│", " ").split())
    raise AssertionError(f"utrcalling {' '.join(map(str, args))} did not stop")


class TestCommonMistakesGiveCleanErrors(unittest.TestCase):
    """Mistakes users make end in a message that names the file or option and what to do.

    Before 6.3.0 most of these ended in a traceback, some after the GTF was read.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.addCleanup(setattr, sys, "excepthook", sys.excepthook)
        # The commands set up the logger if no test has: leave it as it was.
        logger = logging.getLogger("utrcalling")
        self.addCleanup(setattr, logger, "handlers", list(logger.handlers))
        self.addCleanup(logger.setLevel, logger.level)

    def assertCleanError(self, args, *expected):
        code, message = clean_error(*args)
        self.assertEqual(code, runtime.USER_ERROR, message)
        self.assertNotIn("Traceback", message)
        for text in expected:
            self.assertIn(text, message)

    def run_args(self, gtf=GTF, bam=BAM, annotations=ANNOTATIONS, *options):
        return [
            "run",
            gtf,
            "-a",
            bam,
            "-A",
            annotations,
            *QUIET_10X,
            "-o",
            self.tmp / "x.h5ad",
            *options,
        ]

    def test_missing_input_files(self):
        self.assertCleanError(self.run_args(bam="nope.bam"), "There is no BAM file at nope.bam.")
        self.assertCleanError(self.run_args(gtf="nope.gtf"), "There is no GTF file at nope.gtf.")
        self.assertCleanError(
            self.run_args(annotations="nope.csv"),
            "There is no annotations file (.csv) at nope.csv.",
        )
        self.assertCleanError(
            ["call-peaks", "nope.h5ad", self.tmp / "out"],
            "There is no AnnData count matrix (.h5ad) at nope.h5ad.",
        )

    def test_files_of_another_kind(self):
        self.assertCleanError(self.run_args(gtf=BAM), f"{BAM} is a BAM file, not a GTF file.")
        self.assertCleanError(
            self.run_args(annotations=BAM),
            f"{BAM} could not be read as an annotations file (.csv): it is a BAM file.",
        )
        tsv = self.tmp / "anno.tsv"
        tsv.write_text(ANNOTATIONS.read_text().replace(",", "\t"))
        self.assertCleanError(
            self.run_args(annotations=tsv), "its columns are separated by tabs, not commas."
        )
        parquet = TEST_DATA / "test_UTR_reference.parquet"
        self.assertCleanError(
            ["call-peaks", parquet, self.tmp / "out"],
            f"{parquet} could not be read as an AnnData count matrix (.h5ad): it is a parquet",
        )

    def test_a_gff3_file_given_as_the_gtf(self):
        gff3 = self.tmp / "genes.gff3"
        gff3.write_text(
            "##gff-version 3\n"
            "1\tensembl\tthree_prime_UTR\t150\t200\t.\t+\t.\tParent=transcript:T1\n"
        )
        for feature in ([], ["-f", "three_prime_UTR"]):
            with self.subTest(feature=feature):
                self.assertCleanError(
                    self.run_args(gff3, BAM, ANNOTATIONS, *feature),
                    f"{gff3} is a GFF3 file, whose attributes are written key=value",
                    "gffread -T",
                )

    def test_a_bam_file_without_index_is_refused_before_the_gtf(self):
        bam = self.tmp / "sample.bam"
        shutil.copy(BAM, bam)
        with mock.patch("utrcalling.core.utr_reference.read_gtf") as read_gtf:
            self.assertCleanError(
                self.run_args(bam=bam), f"{bam} has no index (.bai)", f"samtools index {bam}"
            )
        read_gtf.assert_not_called()

    def test_a_gtf_of_another_genome_assembly(self):
        gtf = self.tmp / "chr.gtf"
        with gzip.open(GTF, "rt") as lines:
            gtf.write_text(
                "".join(line if line.startswith("#") else "chr" + line for line in lines)
            )
        self.assertCleanError(
            self.run_args(gtf=gtf),
            "shares no chromosome with the UTRs of the GTF: it has 1, 10, 11 and",
            "the GTF chr1, chr10, chr11 and",
            "(chr1 is not 1)",
        )

    def test_unknown_protocols(self):
        args = [
            "run",
            GTF,
            "-a",
            BAM,
            "-A",
            ANNOTATIONS,
            "--no-log-file",
            "-o",
            self.tmp / "x.h5ad",
        ]
        self.assertCleanError(
            [*args, "-p", "11x"], "Unknown protocol platform '11x': expected one of 10x, smartseq"
        )
        self.assertCleanError(
            [*args, "-p", "10x", "-v", "9"],
            "10x has no protocol version 9: give -v/--protocol-version 2 or 3.",
        )
        self.assertCleanError(
            [*args, "-p", "11x", "-b", "optimize"], "Unknown protocol platform '11x'"
        )

    def test_a_matrix_of_the_wrong_kind(self):
        from utrcalling.core import provenance

        adata = __import__("anndata").read_h5ad(TEST_DATA / "anndata_test.h5ad")
        adata.var["utr_name"] = ["U1", "U1", "U2", "U2", "U3", "U3"]
        provenance.record(adata, matrix="peaks")
        adata.write_h5ad(self.tmp / "peaks.h5ad")
        self.assertCleanError(
            ["call-peaks", self.tmp / "peaks.h5ad", self.tmp / "out"],
            "This matrix holds peaks: give the raw sizes that run -r writes",
        )
        self.assertCleanError(
            ["process", "filter-sites", self.tmp / "peaks.h5ad", self.tmp / "f.h5ad", "-g", "Nope"],
            "have no column Nope: they have celltype, cool_annotation.",
        )


class TestUserErrorMessages(unittest.TestCase):
    """What the panel says for each kind of error that users can fix."""

    def test_unreadable_files_say_why_on_one_line(self):
        from utrcalling.core import helpers

        self.assertEqual(helpers._short(ValueError("First line.\nDetails")), "First line")
        self.assertEqual(helpers._short(OSError()), "OSError")

    def test_utrcalling_errors_say_their_own(self):
        self.assertEqual(runtime.user_error_message(InputError("What: do.")), "What: do.")
        self.assertEqual(runtime.user_error_message(ToolError("R: install it.")), "R: install it.")

    def test_memory(self):
        message = runtime.user_error_message(MemoryError())
        self.assertTrue(message.startswith("utrcalling ran out of memory: run it with more memory"))
        self.assertIn("fewer --cores", message)

    def test_files_that_cannot_be_read_or_written(self):
        full = OSError(errno.ENOSPC, "No space left on device", "out.h5ad")
        self.assertEqual(
            runtime.user_error_message(full),
            "A file could not be read or written (out.h5ad): No space left on device.",
        )
        bare = OSError("Unable to synchronously create file")
        self.assertEqual(
            runtime.user_error_message(bare),
            "A file could not be read or written: Unable to synchronously create file.",
        )


class TestMainShowsUserErrorsCleanly(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, sys, "excepthook", sys.excepthook)

    def _main(self, error):
        stderr = io.StringIO()
        with (
            mock.patch.object(runtime, "app", side_effect=error),
            mock.patch.object(sys, "argv", ["utrcalling", "run"]),
            contextlib.redirect_stderr(stderr),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit) as stop,
        ):
            runtime.main()
        return stop.exception.code, " ".join(stderr.getvalue().replace("│", " ").split())

    def test_settings_inputs_tools_files_and_memory(self):
        for error, text in [
            (SettingsError("--x 1: give 2."), "--x 1: give 2."),
            (ToolError("R is missing: install it."), "R is missing: install it."),
            (PermissionError(errno.EACCES, "Permission denied", "out.h5ad"), "(out.h5ad): Perm"),
            (MemoryError(), "ran out of memory"),
        ]:
            with self.subTest(error=type(error).__name__):
                code, message = self._main(error)
                self.assertEqual(code, 2)
                self.assertIn("Error", message)
                self.assertIn(text, message)

    def test_brackets_in_messages_are_text_not_markup(self):
        _, message = self._main(InputError("UMIs match [ACGTN]{8} and [bold]x[/bold]."))
        self.assertIn("UMIs match [ACGTN]{8} and [bold]x[/bold].", message)

    def test_bugs_keep_their_traceback(self):
        with (
            mock.patch.object(runtime, "app", side_effect=KeyError("bug")),
            mock.patch.object(sys, "argv", ["utrcalling", "run"]),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(KeyError),
        ):
            runtime.main()
        self.assertIs(sys.excepthook, runtime.report_bug)

    def test_the_log_file_records_the_error_and_its_traceback(self):
        logger = logging.getLogger("utrcalling")
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        handler = logging.FileHandler(tmp / "run.log")
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)
        self.addCleanup(handler.close)
        console = mock.Mock(spec=logging.StreamHandler)
        console.level = logging.DEBUG
        logger.addHandler(console)
        self.addCleanup(logger.removeHandler, console)
        self._main(InputError("There is no BAM file at nope.bam."))
        handler.flush()
        log = (tmp / "run.log").read_text()
        self.assertIn("There is no BAM file at nope.bam.", log)
        self.assertIn("Traceback", log)
        console.handle.assert_not_called()  # the console has the panel


class TestReportBug(unittest.TestCase):
    def _report(self, error):
        stderr = io.StringIO()
        try:
            raise error
        except BaseException as raised:
            with contextlib.redirect_stderr(stderr):
                runtime.report_bug(type(raised), raised, raised.__traceback__)
        return stderr.getvalue()

    def test_an_unexpected_error_says_where_to_report_it(self):
        report = self._report(KeyError("utr"))
        self.assertIn("Traceback", report)
        self.assertIn("KeyError: 'utr'", report)
        self.assertIn(
            f"stopped on an unexpected error, a bug: please report it at {runtime.ISSUES}", report
        )

    def test_ctrl_c_is_no_bug(self):
        report = self._report(KeyboardInterrupt())
        self.assertIn("KeyboardInterrupt", report)
        self.assertNotIn("please report it", report)


if __name__ == "__main__":
    unittest.main(exit=False, verbosity=2)
