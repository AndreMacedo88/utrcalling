"""Opening input files: errors that name the file and what it should be."""

import gzip
import shutil
import tempfile
import unittest
from pathlib import Path

import pysam

from utrcalling.core import inputs
from utrcalling.core.errors import InputError, MissingFileError

TEST_DATA = Path(__file__).resolve().parent / "test_data"
BAM = TEST_DATA / "test_UTRoldNSCgenome_bwt2_102_sort.bam"
GTF = TEST_DATA / "test_mus_musculus_GRCm38_102.gtf.gz"


class _InTempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)


class TestRequireFile(_InTempDir):
    def test_an_existing_file_comes_back_as_a_path(self):
        path = self.tmp / "genes.gtf"
        path.write_text("text")
        self.assertEqual(inputs.require_file(str(path), "GTF file"), path)

    def test_a_missing_file_is_named_with_what_it_should_be(self):
        with self.assertRaises(MissingFileError) as refusal:
            inputs.require_file("nope.gtf", "GTF file")
        self.assertEqual(str(refusal.exception), "There is no GTF file at nope.gtf.")

    def test_a_directory_is_not_a_file(self):
        with self.assertRaisesRegex(InputError, f"There is no BAM file at {self.tmp}: it is a dir"):
            inputs.require_file(self.tmp, "BAM file")


class TestFileKind(_InTempDir):
    def test_binary_formats_by_their_first_bytes(self):
        (self.tmp / "x.parquet").write_bytes(b"PAR1....")
        (self.tmp / "x.h5ad").write_bytes(b"\x89HDF\r\n")
        self.assertEqual(inputs.file_kind(BAM), "a BAM file")  # BGZF, as gzip
        self.assertEqual(
            inputs.file_kind(self.tmp / "x.parquet"), "a parquet file, such as stored read mappings"
        )
        self.assertEqual(
            inputs.file_kind(self.tmp / "x.h5ad"), "an HDF5 file, such as an .h5ad count matrix"
        )

    def test_text_and_unreadable_gzip_are_no_known_kind(self):
        (self.tmp / "broken.gz").write_bytes(b"\x1f\x8bnot gzip at all")
        (self.tmp / "empty").write_bytes(b"")
        for path in (GTF, self.tmp / "broken.gz", self.tmp / "empty"):
            with self.subTest(path=path.name):
                self.assertIsNone(inputs.file_kind(path))


class TestOpenText(_InTempDir):
    def test_gzip_is_read_from_the_first_bytes_not_the_name(self):
        plain = self.tmp / "plain.gz"
        plain.write_text("line\n")
        packed = self.tmp / "packed.gtf"
        with gzip.open(packed, "wt") as out:
            out.write("line\n")
        for path in (plain, packed):
            with self.subTest(path=path.name), inputs.open_text(path, "GTF file") as text:
                self.assertEqual(text.read(), "line\n")

    def test_a_binary_file_of_another_kind_is_named(self):
        with self.assertRaises(InputError) as refusal, inputs.open_text(BAM, "GTF file"):
            pass
        self.assertEqual(str(refusal.exception), f"{BAM} is a BAM file, not a GTF file.")

    def test_bytes_that_are_not_text(self):
        path = self.tmp / "sites.bed"
        path.write_bytes(b"chr1\t1\t2\n\xff\xfe\n")
        with (
            self.assertRaisesRegex(InputError, f"^{path} is not a BED file: it is not plain or gz"),
            inputs.open_text(path, "BED file") as text,
        ):
            text.read()

    def test_a_cut_gzip_file(self):
        whole = gzip.compress(b"chr1\t1\t2\n" * 1000)
        path = self.tmp / "cut.bed.gz"
        path.write_bytes(whole[: len(whole) // 2])
        with (
            self.assertRaisesRegex(InputError, "is not a BED file: it is not plain or gzipped"),
            inputs.open_text(path, "BED file") as text,
        ):
            text.read()

    def test_a_missing_file(self):
        with self.assertRaises(MissingFileError), inputs.open_text("nope.bed", "BED file"):
            pass


class TestOpenFasta(_InTempDir):
    def test_a_fasta_file_is_indexed_and_read(self):
        path = self.tmp / "genome.fa"
        path.write_text(">1\nACGTACGT\n")
        with inputs.open_fasta(path) as fasta:
            self.assertEqual(fasta.fetch("1", 2, 6), "GTAC")
        self.assertTrue(Path(f"{path}.fai").exists())

    def test_a_missing_genome(self):
        with (
            self.assertRaisesRegex(MissingFileError, "There is no genome FASTA file at nope.fa"),
            inputs.open_fasta("nope.fa"),
        ):
            pass

    def test_a_gzipped_genome_needs_bgzip(self):
        path = self.tmp / "genome.fa.gz"
        path.write_bytes(gzip.compress(b">1\nACGT\n"))
        with self.assertRaises(InputError) as refusal, inputs.open_fasta(path):
            pass
        self.assertIn(
            "could not be read as a genome FASTA file: pysam reads compressed",
            str(refusal.exception),
        )
        self.assertIn("gunzip -c genome.fa.gz | bgzip > genome.fa.gz", str(refusal.exception))

    def test_another_kind_of_file(self):
        with (
            self.assertRaisesRegex(InputError, "as a genome FASTA file: it is a BAM file."),
            inputs.open_fasta(BAM),
        ):
            pass

    def test_text_that_is_not_fasta(self):
        path = self.tmp / "notes.txt"
        path.write_text("hello\n")
        with (
            self.assertRaisesRegex(
                InputError, "it is not FASTA, or pysam could not write its index"
            ),
            inputs.open_fasta(path),
        ):
            pass
        Path(f"{path}.fai").write_text("garbage\n")
        with (
            self.assertRaisesRegex(InputError, r"or its index \(.fai\) does not fit it"),
            inputs.open_fasta(path),
        ):
            pass

    def test_htslib_stays_quiet_after_a_failure(self):
        path = self.tmp / "notes.txt"
        path.write_text("hello\n")
        before = pysam.set_verbosity(3)
        try:
            with self.assertRaises(InputError), inputs.open_fasta(path):
                pass
            self.assertEqual(pysam.set_verbosity(3), 3)  # restored
        finally:
            pysam.set_verbosity(before)


if __name__ == "__main__":
    unittest.main()
