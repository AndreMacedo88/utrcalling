"""The read loop with UMIs in read names: which reads have one, and which are duplicates."""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

from utrcalling.core import protocol, umi_correction, utr_mapping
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

    def _write(self, alignments, contig_length=10_000):
        header = {
            "HD": {"VN": "1.0", "SO": "coordinate"},
            "SQ": [{"SN": "1", "LN": contig_length}],
        }
        with pysam.AlignmentFile(self.bam, "wb", header=header) as out:
            for a in sorted(alignments, key=lambda a: a.reference_start):
                out.write(a)
        pysam.index(self.bam)

    def _map(self, alignments, protocol_):
        """Map *alignments*: (observation ids, UTR sizes, mapping stats)."""
        self._write(alignments)
        _, observations, sizes, stats, _, _, _ = utr_mapping._process_interval_batch(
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
        self.assertListEqual(observations, ["S1"])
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


def _copies(name, umi, start, reads):
    """*reads* PCR copies of one molecule: read 1s with the same UMI and 5' end."""
    return [_read1(f"{name}.{copy}_{umi}", start) for copy in range(reads)]


class TestUmiErrorCorrection(_ReadNameMapping):
    """--umi-error-correction in the read mapping of a BAM file."""

    def setUp(self):
        super().setUp()
        self.reads = [
            *_copies("m1", "ACGTACGT", 1100, 30),
            *_copies("m1-error", "ACGTACGA", 1100, 1),  # one base off m1, one read
            *_copies("m2", "ACGTNCGT", 1100, 1),  # an N: kept, outside the models
            *_copies("m3", "AAAAAAAA", 1200, 12),
            *_copies("m4", "TTTTTTTT", 1200, 12),
        ]

    def _mapping(self, protocol_, reads=None, intervals=None, **kwargs):
        self._write(self.reads if reads is None else reads, **kwargs.pop("bam", {}))
        return utr_mapping.map_reads_to_utr(
            self.bam, UTR if intervals is None else intervals, protocol_, **kwargs
        )

    def test_removes_the_error_and_keeps_the_rest(self):
        on = self._mapping(
            self._protocol("bulk_5prime", umi_length=8, umi_error_correction=True), parallel=False
        )
        self.assertListEqual(on["utr_size"].tolist(), [400, 400, 300, 300])
        self.assertListEqual(on["observation_id"].tolist(), ["S1"] * 4)
        off = self._mapping(self._protocol("bulk_5prime", umi_length=8), parallel=False)
        self.assertListEqual(off["utr_size"].tolist(), [400, 400, 400, 300, 300])

    def test_records_the_model_only_when_on(self):
        on = self._mapping(
            self._protocol("bulk_5prime", umi_length=8, umi_error_correction=True), parallel=False
        )
        model = on.attrs["umi_error_model"]
        self.assertListEqual(
            list(model),
            [
                "error_rate_per_base",
                "default_error_rate_used",
                "effective_umi_space_share",
                "umis_removed",
            ],
        )
        self.assertEqual(model["umis_removed"], 1)
        # The fit: m1-error's read over 8 bases of the parents' 54 reads (m1, m3, m4).
        self.assertAlmostEqual(model["error_rate_per_base"], 1 / (8 * 54))
        self.assertFalse(model["default_error_rate_used"])
        self.assertTrue(on.attrs["mapping_settings"]["umi_error_correction"])
        # The mapping summary has its usual steps; its molecules are after the correction.
        self.assertTupleEqual(tuple(on.attrs["mapping_summary"]), utr_mapping.MAPPING_STEPS)
        self.assertEqual(on.attrs["mapping_summary"]["reads"], 56)
        self.assertEqual(on.attrs["mapping_summary"]["molecules"], 4)

        off = self._mapping(self._protocol("bulk_5prime", umi_length=8), parallel=False)
        self.assertNotIn("umi_error_model", off.attrs)
        self.assertNotIn("umi_error_correction", off.attrs["mapping_settings"])
        self.assertEqual(off.attrs["mapping_summary"]["molecules"], 5)

    def test_without_errors_it_keeps_what_position_keeps(self):
        reads = [r for r in self.reads if "error" not in r.query_name]
        on = self._mapping(
            self._protocol("bulk_5prime", umi_length=8, umi_error_correction=True),
            reads,
            parallel=False,
        )
        off = self._mapping(self._protocol("bulk_5prime", umi_length=8), reads, parallel=False)
        pd.testing.assert_frame_equal(on, off)

    def test_the_read_loop_counts_reads_per_umi(self):
        self._write(self.reads)
        protocol_ = self._protocol("bulk_5prime", umi_length=8, umi_error_correction=True)
        _, observations, sizes, stats, umi_reads, _, _ = utr_mapping._process_interval_batch(
            self.bam, list(UTR.items()), protocol_, "first", batch_idx=None
        )
        self.assertListEqual(sizes, [400, 400, 400, 300, 300])  # before the correction
        self.assertListEqual(observations, ["S1"] * 5)
        self.assertEqual(stats["molecules"], 5)
        self.assertListEqual(list(umi_reads.reads), [30, 1, 1, 12, 12])
        self.assertListEqual(
            list(umi_reads.umis),
            [umi_correction.encode_umi(u) for u in ("ACGTACGT", "ACGTACGA")]
            + [-1]
            + [umi_correction.encode_umi(u) for u in ("AAAAAAAA", "TTTTTTTT")],
        )
        # 5' ends numbered by observation and size: 300 before 400.
        self.assertListEqual(list(umi_reads.sites), [1, 1, 1, 0, 0])
        self.assertEqual(umi_reads.n_sites, 2)
        off = self._protocol("bulk_5prime", umi_length=8)
        self.assertIsNone(
            utr_mapping._process_interval_batch(self.bam, list(UTR.items()), off, "first", None)[4]
        )

    def test_parallel_and_sequential_paths_agree(self):
        # 60 UTRs, more than the 50 above which intervals are mapped in parallel,
        # each with a molecule, an error of it and a second molecule.
        rng = np.random.default_rng(2)
        intervals, reads = {}, []
        for number in range(60):
            start = 1_000 + 1_000 * number
            intervals[f"UTR{number}"] = utr_mapping._IntervalData("1", start, start + 500, "+")
            m1, m2 = (int(umi) for umi in rng.choice(4**8, 2, replace=False))
            error = umi_correction.neighbours(m1, 8)[number % 24]
            for name, umi, offset, copies in [
                ("m1", m1, 100, 20 + number),
                ("e", error, 100, 1),
                ("m2", m2, 100 + number % 3, 3),
            ]:
                umi_bases = umi_correction.decode_umi(umi, 8)
                reads += _copies(f"u{number}{name}", umi_bases, start + offset, copies)
        protocol_ = self._protocol("bulk_5prime", umi_length=8, umi_error_correction=True)
        bam = {"contig_length": 70_000}
        parallel = self._mapping(protocol_, reads, intervals, bam=bam, parallel=True, n_jobs=2)
        sequential = self._mapping(protocol_, reads, intervals, bam=bam, parallel=False)
        pd.testing.assert_frame_equal(parallel, sequential)
        self.assertDictEqual(parallel.attrs, sequential.attrs)
        self.assertEqual(parallel.attrs["umi_error_model"]["umis_removed"], 60)

    def test_a_small_library_takes_the_default_error_rate(self):
        # No UMI has 10 reads: nothing to measure the error rate on.
        reads = [*_copies("m1", "ACGTACGT", 1100, 5), *_copies("e", "ACGTACGA", 1100, 1)]
        protocol_ = self._protocol("bulk_5prime", umi_length=8, umi_error_correction=True)
        with self.assertLogs("utrcalling", level="WARNING") as logs:
            mappings = self._mapping(protocol_, reads, parallel=False)
        self.assertIn("Too few UMIs with 10 or more reads", logs.output[0])
        self.assertIn("the default rate of 0.001 per base was used", logs.output[0])
        model = mappings.attrs["umi_error_model"]
        self.assertTrue(model["default_error_rate_used"])
        self.assertEqual(model["error_rate_per_base"], umi_correction.DEFAULT_ERROR_RATE)
        self.assertEqual(len(mappings), 1)  # the error of a 5-read UMI, still removed
