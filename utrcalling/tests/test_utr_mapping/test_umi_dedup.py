"""The read loop with UMIs in read names: which reads have one, and which are duplicates."""

import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pysam

from utrcalling.core import protocol, utr_mapping
from utrcalling.core.utr_mapping import _IntervalData

# A 5' UTR on the + strand: a read 1 starting at 1100 starts 400 nt before its end.
UTR = {"UTR1": _IntervalData("1", 1000, 1500, "+")}
FIRST_OF_PROPER_PAIR = 0x1 | 0x2 | 0x40


def _read1(name, start, flag=FIRST_OF_PROPER_PAIR, length=50):
    """Read 1 of a proper pair on contig "1", starting at *start*."""
    a = pysam.AlignedSegment()
    a.query_name = name
    a.query_sequence = "A" * length
    a.flag = flag
    a.reference_id = 0
    a.reference_start = start
    a.mapping_quality = 255
    a.cigar = [(0, length)]
    a.query_qualities = pysam.qualitystring_to_array("C" * length)
    a.next_reference_id = 0
    a.next_reference_start = start + 200
    a.template_length = 250
    return a


class _ReadNameMapping(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.bam = str(self.tmp / "S1.bam")

    def _protocol(self, platform="smart-seq_cap-readname", **kwargs):
        return protocol.create(
            platform,
            3,
            annotations=pd.DataFrame({"sample_id": ["S1"]}),
            alignments=self.bam,
            **kwargs,
        )

    def _write(self, alignments):
        header = {"HD": {"VN": "1.0", "SO": "coordinate"}, "SQ": [{"SN": "1", "LN": 10_000}]}
        with pysam.AlignmentFile(self.bam, "wb", header=header) as out:
            for a in sorted(alignments, key=lambda a: a.reference_start):
                out.write(a)
        pysam.index(self.bam)

    def _map(self, alignments, protocol_):
        """Map *alignments*: (observation ids, UTR sizes, mapping stats)."""
        self._write(alignments)
        _, observations, sizes, stats = utr_mapping._process_interval_batch(
            self.bam, list(UTR.items()), protocol_, protocol_.read_in_pair, batch_idx=None
        )
        return observations, sizes, stats


class TestUmisInReadNames(_ReadNameMapping):
    def test_seven_and_eight_nt_umis(self):
        reads = [_read1("a_ACGTACGT", 1100), _read1("b_ACGTACG", 1200)]
        _, sizes, stats = self._map(reads, self._protocol())
        self.assertListEqual(sizes, [400])  # 8 nt by default: the 7-nt UMI is skipped
        self.assertEqual(stats["no_umi"], 1)
        _, sizes, _ = self._map(reads, self._protocol(umi_length=7))
        self.assertListEqual(sizes, [300])
        _, sizes, _ = self._map(reads, self._protocol(umi_length=None))
        self.assertListEqual(sizes, [400, 300])

    def test_read_ids_with_underscores(self):
        reads = [_read1("SRR1.1_lane_2_ACGTACGT", 1100), _read1("SRR1.2_lane_2_TTTTACGT", 1100)]
        _, sizes, stats = self._map(reads, self._protocol())
        self.assertListEqual(sizes, [400, 400])  # two UMIs, two molecules
        self.assertEqual(stats["molecules"], 2)

    def test_reads_without_a_umi_are_skipped_and_counted(self):
        # Before 5.4.0, the first of these stopped the run (IndexError, AssertionError).
        reads = [
            _read1("no-underscore", 1100),
            _read1("bad_ACGTXCGT", 1100),
            _read1("short_ACGT", 1100),
            _read1("good_ACGTACGT", 1100),
        ]
        observations, sizes, stats = self._map(reads, self._protocol())
        self.assertListEqual(sizes, [400])
        self.assertListEqual(observations, [self.bam])
        self.assertEqual(stats["no_umi"], 3)
        self.assertEqual(stats["reads"], 1)


class TestDuplicatesPerPosition(_ReadNameMapping):
    """Two molecules of one 5' UTR that share a UMI, at different 5' ends."""

    def setUp(self):
        super().setUp()
        self.reads = [
            _read1("m1_ACGTACGT", 1100),
            _read1("m1-copy_ACGTACGT", 1100),  # a PCR copy of m1: one molecule
            _read1("m2_ACGTACGT", 1250),  # same UMI, another 5' end
        ]

    def test_position_counts_them_apart(self):
        _, sizes, stats = self._map(self.reads, self._protocol(dedup_strategy="position"))
        self.assertListEqual(sizes, [400, 250])
        self.assertEqual(stats["reads"], 3)
        self.assertEqual(stats["molecules"], 2)

    def test_one_key_per_utr_merges_them(self):
        # The default of smart-seq_cap-readname, unchanged: the first read in the BAM file.
        _, sizes, stats = self._map(self.reads, self._protocol())
        self.assertListEqual(sizes, [400])
        self.assertEqual(stats["molecules"], 1)

    def test_bulk_5prime_counts_them_apart_by_default(self):
        observations, sizes, _ = self._map(self.reads, self._protocol("bulk_5prime"))
        self.assertListEqual(sizes, [400, 250])
        self.assertListEqual(observations, ["S1", "S1"])


class TestDeduplicateByPosition(unittest.TestCase):
    def test_keys_are_barcode_umi_and_size(self):
        barcodes = ["c1", "c1", "c1", "c2", "c1"]
        umis = ["U1", "U1", "U1", "U1", "U2"]
        sizes = [10, 10, 20, 10, 10]
        names = ["a", "b", "c", "d", "e"]
        kept = utr_mapping.deduplicate_reads_by_position(umis, [barcodes, sizes, names])
        self.assertListEqual(
            kept, [["c1", "c1", "c2", "c1"], [10, 20, 10, 10], ["a", "c", "d", "e"]]
        )


class TestMissingUmiWarning(_ReadNameMapping):
    """map_reads_to_utr warns when most reads have no UMI that the protocol can read."""

    def _mapping(self, reads, protocol_):
        self._write(reads)
        intervals = {"UTR1": UTR["UTR1"]}
        return utr_mapping.map_reads_to_utr(self.bam, intervals, protocol_, parallel=False)

    def test_umis_of_another_length(self):
        reads = [_read1(f"r{i}_ACGTACG", 1100 + i) for i in range(3)]
        protocol_ = self._protocol()
        with self.assertLogs("utrcalling", level="WARNING") as logs:
            mappings = self._mapping(reads, protocol_)
        self.assertIn("3 of the 3 reads of", logs.output[0])
        self.assertIn("have no UMI of 8 nt that the protocol can read", logs.output[0])
        self.assertIn("Check the UMI length (--umi-length)", logs.output[0])
        self.assertEqual(len(mappings), 0)
        self.assertDictEqual(
            mappings.attrs["mapping_settings"], {"dedup_strategy": "keep_first", "umi_length": 8}
        )

    def test_protocols_without_a_umi_length_give_no_hint(self):
        tagless = [_read1(f"r{i}", 1100 + i) for i in range(3)]  # no UB tags
        protocol_ = protocol.create(
            "5prime10x", 1, annotations=pd.DataFrame({"sample": ["S1"]}), alignments=self.bam
        )
        # 5' 10x reads its barcode from a tag: give the reads one, but no UMI.
        for read in tagless:
            read.tags = [("CB", "AAAA-1")]
        with self.assertLogs("utrcalling", level="WARNING") as logs:
            self._mapping(tagless, protocol_)
        self.assertIn("have no UMI that the protocol can read", logs.output[0])
        self.assertNotIn("--umi-length", logs.output[0])

    def test_no_warning_when_most_reads_have_one(self):
        reads = [_read1("a_ACGTACGT", 1100), _read1("b_TTTTACGT", 1101), _read1("c", 1102)]
        protocol_ = self._protocol()
        with self.assertNoLogs("utrcalling", level="WARNING"):
            mappings = self._mapping(reads, protocol_)
        self.assertEqual(len(mappings), 2)
