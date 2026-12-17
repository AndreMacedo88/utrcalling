"""The BAM files are checked before any work: each a BAM file, with an index (6.3.0)."""

import shutil
import tempfile
import unittest
from pathlib import Path

from utrcalling.core import utr_mapping
from utrcalling.core.errors import InputError, MissingFileError

TEST_DATA = Path(__file__).resolve().parents[1] / "test_data"
BAM = TEST_DATA / "test_UTRoldNSCgenome_bwt2_102_sort.bam"


class TestCheckAlignments(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_an_indexed_bam_file_passes(self):
        utr_mapping.check_alignments([str(BAM)])
        utr_mapping.check_alignments([str(BAM)], {"1", "chrUn"})

    def test_a_missing_file(self):
        with self.assertRaisesRegex(MissingFileError, "^There is no BAM file at nope.bam.$"):
            utr_mapping.check_alignments([str(BAM), "nope.bam"])

    def test_files_that_are_not_bam_files(self):
        text = self.tmp / "reads.sam"
        text.write_text("@HD\tVN:1.6\nnot a BAM file\n")
        with self.assertRaisesRegex(InputError, f"^{text} could not be read as a BAM file: "):
            utr_mapping.check_alignments([str(text)])
        parquet = TEST_DATA / "test_UTR_reference.parquet"
        with self.assertRaisesRegex(
            InputError, f"^{parquet} could not be read as a BAM file: it is a parquet file"
        ):
            utr_mapping.check_alignments([str(parquet)])

    def test_a_bam_file_without_index(self):
        bam = self.tmp / "sample.bam"
        shutil.copy(BAM, bam)
        with self.assertRaises(InputError) as refusal:
            utr_mapping.check_alignments([str(bam)])
        self.assertEqual(
            str(refusal.exception),
            f"{bam} has no index (.bai) next to it: sort it if it is not, and index it with "
            f"samtools index {bam}.",
        )

    def test_chromosomes_of_another_assembly(self):
        with self.assertRaises(InputError) as refusal:
            utr_mapping.check_alignments([str(BAM)], {"chr1", "chr2"})
        message = str(refusal.exception)
        self.assertRegex(message, f"^{BAM} shares no chromosome with the UTRs of the GTF: it has ")
        self.assertIn("and the GTF chr1, chr2. Give the GTF of the genome assembly", message)


if __name__ == "__main__":
    unittest.main()
