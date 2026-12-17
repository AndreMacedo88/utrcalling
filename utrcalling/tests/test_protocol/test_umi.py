"""UMIs: how protocols read them, of which length, and how they remove duplicates by them."""

import unittest

import pandas as pd
import pysam

from utrcalling.core import protocol, utr_mapping

ANNOTATIONS = pd.DataFrame({"sample_id": ["S1"]})


def _read(name="read", sequence="ACGT" * 10):
    a = pysam.AlignedSegment()
    a.query_name = name
    a.query_sequence = sequence
    return utr_mapping._PySamAdapter(a)


def _create(platform, version=3, **kwargs):
    return protocol.create(platform, version, annotations=ANNOTATIONS, **kwargs)


class TestUmiFromReadName(unittest.TestCase):
    """The UMI is the read name's last field, as UMI-tools writes it."""

    def test_the_last_field(self):
        self.assertEqual(protocol.umi_from_read_name("VH00211:1:A:1:1403:7_ACGTACGT"), "ACGTACGT")
        # Read IDs with "_" keep their UMI: before 5.4.0, the second field was taken.
        self.assertEqual(protocol.umi_from_read_name("SRR1_2_ACGTACG", 7), "ACGTACG")
        # Two UMIs (a 5' and a 3' tag): the last one.
        self.assertEqual(protocol.umi_from_read_name("read_ACGTACGT_TTTGGGA"), "TTTGGGA")

    def test_names_without_a_umi(self):
        for name, length in [
            ("read", None),  # no "_"
            ("read_", None),  # empty field
            ("read_ACGTXCGT", None),  # not a base
            ("read_acgtacgt", None),  # bases in upper case only
            ("read_ACGTACG", 8),  # another length
        ]:
            with self.subTest(name=name):
                self.assertIsNone(protocol.umi_from_read_name(name, length))

    def test_unread_bases_are_part_of_the_umi(self):
        self.assertEqual(protocol.umi_from_read_name("read_ACGNACGT", 8), "ACGNACGT")
        self.assertTrue(protocol.is_umi("NNNN"))
        self.assertFalse(protocol.is_umi(""))


class TestReadNameProtocol(unittest.TestCase):
    """smart-seq_cap-readname reads 8-nt UMIs by default, any length with None."""

    def test_eight_nt_by_default(self):
        p = _create("smart-seq_cap-readname")
        self.assertEqual(p.umi_length, 8)
        read = _read("id_ACGTACGT")
        self.assertTupleEqual(p.get_reads_identity(read, bam_name="S1.bam"), ("ACGTACGT", "S1.bam"))
        # A 7-nt UMI used to stop the run with an AssertionError: now the read has none.
        self.assertTupleEqual(
            p.get_reads_identity(_read("id_ACGTACG"), bam_name="S1.bam"), (None, "S1.bam")
        )
        self.assertTupleEqual(
            p.get_reads_identity(_read("no-umi"), bam_name="S1.bam"), (None, "S1.bam")
        )

    def test_seven_nt(self):
        p = _create("smart-seq_cap-readname", umi_length=7)
        self.assertEqual(p.get_reads_identity(_read("my_read_ACGTACG"))[0], "ACGTACG")
        self.assertIsNone(p.get_reads_identity(_read("my_read_ACGTACGT"))[0])

    def test_any_length(self):
        p = _create("smart-seq_cap-readname", umi_length=None)
        self.assertIsNone(p.umi_length)
        self.assertEqual(p.get_reads_identity(_read("r_ACG"))[0], "ACG")
        self.assertEqual(p.get_reads_identity(_read("r_ACGTACGTACGT"))[0], "ACGTACGTACGT")


class TestTagProtocol(unittest.TestCase):
    """smart-seq_cap reads the UMI_LENGTH nt after its tag in the read sequence."""

    def test_the_umi_length_sets_how_many_nt(self):
        sequence = protocol.ProtocolCapseqSmartseq3.umi_tag + "ACGTACGT" + "TTTT"
        self.assertEqual(
            _create("smart-seq_cap").get_reads_identity(_read(sequence=sequence))[0], "ACGTACGT"
        )
        seven = _create("smart-seq_cap", umi_length=7)
        self.assertEqual(seven.get_reads_identity(_read(sequence=sequence))[0], "ACGTACG")

    def test_any_length_is_refused(self):
        with self.assertRaisesRegex(ValueError, "needs the UMI's length"):
            _create("smart-seq_cap", umi_length=None)


class TestUmiLengthSetting(unittest.TestCase):
    def test_protocols_whose_layout_fixes_the_umi_take_no_length(self):
        for platform, version in [("10x", 3), ("5prime10x", 1), ("standard_10x", 3)]:
            with (
                self.subTest(platform=platform),
                self.assertRaisesRegex(ValueError, "takes no --umi-length"),
            ):
                _create(platform, version, umi_length=10)
        # None, the default, is no setting for them.
        self.assertIsNone(_create("10x", umi_length=None).umi_length)

    def test_lengths_are_whole_numbers_of_nt(self):
        for value in (0, -1, True, 7.5, "8"):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "give a whole number of nt"),
            ):
                _create("smart-seq_cap-readname", umi_length=value)


class TestDedupStrategySetting(unittest.TestCase):
    def test_defaults(self):
        expected = {
            ("10x", 3): "keep_first",
            ("smart-seq_cap-readname", 3): "keep_first",
            ("standard_10x", 3): "keep_max",
            ("bulk_pe", 1): "fragment",
            ("bulk_5prime", 1): "position",
        }
        for (platform, version), strategy in expected.items():
            with self.subTest(platform=platform):
                self.assertEqual(_create(platform, version).dedup_strategy, strategy)

    def test_protocols_with_umis_take_another(self):
        for platform, version in [
            ("smart-seq_cap-readname", 3),
            ("standard_10x", 3),
            ("smartseq", 3),
        ]:
            for strategy in protocol.UMI_DEDUP_STRATEGIES:
                with self.subTest(platform=platform, strategy=strategy):
                    made = _create(platform, version, dedup_strategy=strategy)
                    self.assertEqual(made.dedup_strategy, strategy)

    def test_unknown_strategies_and_protocols_without_umis_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown duplicate removal 'fragment'"):
            _create("smart-seq_cap-readname", dedup_strategy="fragment")
        for platform in ("truseq", "bulk_pe", "standard_smartseq"):
            with (
                self.subTest(platform=platform),
                self.assertRaisesRegex(ValueError, "reads no UMIs, so it cannot remove"),
            ):
                _create(platform, dedup_strategy="position")


class TestBulkFivePrime(unittest.TestCase):
    """bulk_5prime: bulk 5' libraries, UMI in the read name, duplicates per position."""

    def setUp(self):
        self.annotations = pd.DataFrame({"sample_id": ["S1", "S2"], "batch": [1, 2]})
        self.bams = ["aligned/S1/S1.capped.bam", "aligned/S2/S2.capped.bam"]

    def test_settings(self):
        p = protocol.create("bulk-5prime", 1, annotations=self.annotations, alignments=self.bams)
        self.assertIsInstance(p, protocol.ProtocolBulkFivePrime)
        self.assertEqual(p.utr_end, "five_prime")
        self.assertEqual(p.read_in_pair, "first")
        self.assertEqual(p.dedup_strategy, "position")
        self.assertIsNone(p.umi_length)
        self.assertIsNone(p.template_switching_oligo)
        self.assertEqual(p.get_reads_identity(_read("id_ACGTACG"))[0], "ACGTACG")
        # 7 nt only, when asked
        seven = protocol.create(
            "bulk_5prime", 1, annotations=self.annotations, alignments=self.bams, umi_length=7
        )
        self.assertIsNone(seven.get_reads_identity(_read("id_ACGTACGT"))[0])

    def test_observations_are_the_sample_ids(self):
        p = protocol.create("bulk_5prime", 1, annotations=self.annotations, alignments=self.bams)
        self.assertEqual(p.get_observation_id(self.bams[1], "2"), "S2")
        labelled = protocol.create(
            "bulk_5prime",
            1,
            annotations=self.annotations,
            alignments=self.bams,
            label_batches=True,
        )
        self.assertEqual(labelled.get_observation_id(self.bams[1], "2"), "S2-2")
        # A BAM file that no sample ID names keeps its path.
        self.assertEqual(p.get_observation_id("other.bam"), "other.bam")


class TestMappingSettings(unittest.TestCase):
    """What the read mappings record about their molecules."""

    def test_each_kind_of_protocol(self):
        expected = {
            ("smart-seq_cap-readname", 3): {"dedup_strategy": "keep_first", "umi_length": 8},
            ("bulk_5prime", 1): {"dedup_strategy": "position", "umi_length": "any"},
            ("10x", 3): {"dedup_strategy": "keep_first"},
            ("bulk_pe", 1): {"dedup_strategy": "fragment"},
            ("truseq", 1): {"dedup_strategy": "none"},
        }
        for (platform, version), settings in expected.items():
            with self.subTest(platform=platform):
                made = _create(platform, version)
                self.assertDictEqual(utr_mapping.mapping_settings(made), settings)


class TestUmiErrorCorrectionSetting(unittest.TestCase):
    """umi_error_correction: off by default; on only where it can work."""

    def test_off_by_default_everywhere(self):
        for platform, version in [
            ("10x", 3),
            ("5prime10x", 1),
            ("smartseq", 3),
            ("smart-seq_cap", 3),
            ("smart-seq_cap-readname", 3),
            ("bulk_5prime", 1),
            ("standard_10x", 3),
            ("standard_smartseq", 3),
            ("truseq", 1),
            ("bulk_pe", 1),
        ]:
            with self.subTest(platform=platform):
                self.assertFalse(_create(platform, version).umi_error_correction)

    def test_on_with_umis_of_a_fixed_length_and_duplicates_per_position(self):
        for platform, version, settings in [
            ("bulk_5prime", 1, {"umi_length": 8}),
            ("bulk_5prime", 1, {"umi_length": 7}),
            ("smart-seq_cap-readname", 3, {"dedup_strategy": "position"}),  # 8 nt by default
            ("smart-seq_cap", 3, {"dedup_strategy": "position"}),
        ]:
            with self.subTest(platform=platform, **settings):
                made = _create(platform, version, umi_error_correction=True, **settings)
                self.assertTrue(made.umi_error_correction)

    def test_other_duplicate_removals_are_refused(self):
        for strategy in ("keep_first", "keep_max"):
            with (
                self.subTest(strategy=strategy),
                self.assertRaisesRegex(
                    ValueError,
                    r"needs duplicates removed per position \(--dedup-strategy position; "
                    rf"ProtocolBulkFivePrime removes them by {strategy}\)\.",
                ),
            ):
                _create(
                    "bulk_5prime",
                    1,
                    umi_length=8,
                    dedup_strategy=strategy,
                    umi_error_correction=True,
                )
        # smart-seq_cap-readname removes them by keep_first unless told otherwise.
        with self.assertRaisesRegex(ValueError, "removes them by keep_first"):
            _create("smart-seq_cap-readname", umi_error_correction=True)

    def test_protocols_without_umis_are_refused(self):
        # bulk_pe removes duplicates by fragment: it has no UMIs either.
        for platform in ("truseq", "bulk_pe", "standard_smartseq"):
            with (
                self.subTest(platform=platform),
                self.assertRaisesRegex(ValueError, r"needs UMIs, and Protocol\w+ reads none\."),
            ):
                _create(platform, umi_error_correction=True)

    def test_umis_of_any_length_are_refused(self):
        for settings in ({}, {"umi_length": None}):
            with (
                self.subTest(**settings),
                self.assertRaisesRegex(
                    ValueError,
                    r"needs a fixed UMI length \(--umi-length N; ProtocolBulkFivePrime reads "
                    r"UMIs of any length\)\.",
                ),
            ):
                _create("bulk_5prime", 1, umi_error_correction=True, **settings)
        with self.assertRaisesRegex(ValueError, "UMIs of at most 12 nt \\(they have 13\\)"):
            _create("bulk_5prime", 1, umi_length=13, umi_error_correction=True)

    def test_protocols_that_take_no_umi_length_are_refused(self):
        with self.assertRaisesRegex(
            ValueError,
            r"needs a fixed UMI length \(--umi-length N; only the protocols that read the UMI "
            r"from the read name or after a tag take one\)\.",
        ):
            _create("10x", 3, dedup_strategy="position", umi_error_correction=True)

    def test_the_message_names_each_missing_condition(self):
        with self.assertRaisesRegex(
            ValueError,
            r"needs duplicates removed per position \(.*keep_first\) and a fixed UMI length",
        ):
            _create("smart-seq_cap-readname", umi_length=None, umi_error_correction=True)

    def test_only_true_or_false(self):
        with self.assertRaisesRegex(ValueError, "UMI error correction 'yes': give True or False"):
            _create("bulk_5prime", 1, umi_length=8, umi_error_correction="yes")

    def test_logged_only_when_on(self):
        with self.assertLogs("utrcalling", level="INFO") as logs:
            _create("bulk_5prime", 1, umi_length=8, umi_error_correction=True)
            _create("bulk_5prime", 1, umi_length=8)
        protocol_logs = [line for line in logs.output if "Protocol:" in line]
        self.assertIn("║ UMI error correction: on", protocol_logs[0])
        self.assertNotIn("UMI error correction", protocol_logs[1])

    def test_mapping_settings_record_it_only_when_on(self):
        on = _create("bulk_5prime", 1, umi_length=8, umi_error_correction=True)
        self.assertDictEqual(
            utr_mapping.mapping_settings(on),
            {
                "dedup_strategy": "position",
                "umi_length": 8,
                "umi_error_correction": True,
                "umi_error_algorithm": "cap_phospho_ranked_v1",
            },
        )
        off = _create("bulk_5prime", 1, umi_length=8)
        self.assertDictEqual(
            utr_mapping.mapping_settings(off), {"dedup_strategy": "position", "umi_length": 8}
        )
