import copy
import os
import unittest
from pathlib import Path

import pandas as pd
import pysam

from utrcalling.core import module_log, process_mapped_reads, protocol, utr_mapping

# make sure file paths resolve correctly for the test case
os.chdir(str(Path(__file__).resolve().parents[1]))


class Test10x(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        utr_regions = pd.read_parquet("./test_data/test_UTR_reference.parquet")
        intervals = utr_mapping.generate_utr_intervals(utr_regions=utr_regions)
        alignment_1 = "./test_data/test_UTRoldNSCgenome_bwt2_102_sort.bam"
        alignment_2 = "./test_data/test_UTRyoungNSCgenome_bwt2_102_sort.bam"
        cls.protocol = protocol.create(
            platform="10x",
            version=2,
            alignments=[alignment_1, alignment_2],
            annotations="./test_data/smartseq3_anno.csv",
            merge_method="intersection",
        )
        cls.mappings = [
            utr_mapping.map_reads_to_utr(
                alignment, intervals, cls.protocol, read="first", batch_idx=str(i + 1)
            )
            for i, alignment in enumerate([alignment_1, alignment_2])
        ]


class TestFilterUtrSizes(Test10x):
    def setUp(self) -> None:
        merged = process_mapped_reads.merge_samples_utr_sizes(
            copy.deepcopy(self.mappings), method=self.protocol.merge_method
        )

        # modify the data to check for successful filtering.
        # Replace utr_size values for ENSMUSG00000001036 with alternating 1 and 798
        mask = merged["utr_name"] == "ENSMUSG00000001036"
        utr_rows = merged[mask].index
        new_sizes = [1, 798, 1, 798, 1, 798]
        for i, idx in enumerate(utr_rows):
            merged.at[idx, "utr_size"] = new_sizes[i]

        self.filtered = self.protocol.filter_utr_sizes(merged, threshold=1)

    def test_number_of_features(self) -> None:
        n_unique_utrs = len(self.filtered["utr_name"].unique())
        self.assertEqual(n_unique_utrs, 61)

    def test_is_filtered(self):
        utr_data = self.filtered[self.filtered["utr_name"] == "ENSMUSG00000001036"]
        self.assertListEqual(
            utr_data["observation_id"].tolist(),
            [
                "CTAATGGCATTCGACA-1",
                "CCCAGTTTCGCTTGTC-1",
                "TATTACCAGGATTCGG-2",
            ],
        )
        self.assertListEqual(
            utr_data["utr_size"].tolist(),
            [798, 798, 798],
        )


class TestSmartSeqCapPhosphoReadname(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        utr_regions = pd.read_parquet("./test_data/test_UTR_reference_5prime.parquet")
        intervals = utr_mapping.generate_utr_intervals(utr_regions=utr_regions)
        cls.alignment = "./test_data/test_CapPhospho_genome_102_coordsort.bam"
        cls.protocol = protocol.create(
            platform="smart-seq_cap-readname",
            version=3,
            alignments=cls.alignment,
            annotations="./test_data/smartseq3_anno.csv",
        )
        cls.mappings = utr_mapping.map_reads_to_utr(
            cls.alignment, intervals, cls.protocol, read="first"
        )


class TestFilterUtrSizesSmartSeqCap(TestSmartSeqCapPhosphoReadname):
    def setUp(self) -> None:
        mappings = self.mappings.copy()
        # modify the data to check for successful filtering. Original was [44, 23, 19].
        # Replace the second utr_size with 1 for ENSMUSG00000023905
        mask = mappings["utr_name"] == "ENSMUSG00000023905"
        utr_rows = mappings[mask].index
        new_sizes = [44, 1, 19]
        for i, idx in enumerate(utr_rows):
            mappings.at[idx, "utr_size"] = new_sizes[i]

        self.filtered = self.protocol.filter_utr_sizes(mappings)

    def test_number_of_features(self) -> None:
        # For 5'UTRs we don't want filtering by default — all rows stay
        total_rows = len(self.filtered)
        self.assertEqual(total_rows, len(self.mappings))

    def test_is_filtered(self):
        # For 5'UTRs we don't want filtering by default — all rows stay including size=1
        utr_data = self.filtered[self.filtered["utr_name"] == "ENSMUSG00000023905"]
        self.assertListEqual(
            utr_data["observation_id"].tolist(),
            [self.alignment] * 3,
        )
        self.assertListEqual(
            utr_data["utr_size"].tolist(),
            [44, 1, 19],
        )


class TestStandardTenxCreation(unittest.TestCase):
    """Test creation and properties of standard 10x protocols."""

    def test_create_standard_10x_v3(self):
        p = protocol.create(
            "standard_10x",
            3,
            annotations=pd.DataFrame({"sample": ["test"]}),
        )
        self.assertIsInstance(p, protocol.ProtocolStandardTenx3)

    def test_create_standard_10x_v2(self):
        p = protocol.create(
            "standard_10x",
            2,
            annotations=pd.DataFrame({"sample": ["test"]}),
        )
        self.assertIsInstance(p, protocol.ProtocolStandardTenx2)

    def test_standard_10x_properties(self):
        p = protocol.create(
            "standard_10x",
            3,
            annotations=pd.DataFrame({"sample": ["test"]}),
        )
        self.assertTrue(p.has_umi)
        self.assertEqual(p.dedup_strategy, "keep_max")
        self.assertEqual(p.read_in_pair, "any")

    def test_standard_10x_aliases(self):
        """Alternative platform name spellings."""
        for name in ("standard_10x", "standard_10_x", "standard_tenx"):
            p = protocol.create(
                name,
                3,
                annotations=pd.DataFrame({"sample": ["test"]}),
            )
            self.assertIsInstance(p, protocol.ProtocolStandardTenx3)

    def test_standard_10x_strand_convention_is_sense(self):
        """Cell Ranger 10x 3' v3 R2 aligns sense to the gene, so standard_10x
        overrides the ProtocolThreePrime default to require matching strands."""
        p = protocol.create(
            "standard_10x",
            3,
            annotations=pd.DataFrame({"sample": ["test"]}),
        )
        # + strand UTR → + strand read passes; - strand read is wrong-strand
        self.assertTrue(p.check_strand_matches("+", "+"))
        self.assertFalse(p.check_strand_matches("-", "+"))
        # - strand UTR → - strand read passes; + strand read is wrong-strand
        self.assertTrue(p.check_strand_matches("-", "-"))
        self.assertFalse(p.check_strand_matches("+", "-"))

    def test_standard_10x_unsupported_version(self):
        with self.assertRaises(NotImplementedError):
            protocol.create(
                "standard_10x",
                1,
                annotations=pd.DataFrame({"sample": ["test"]}),
            )


class TestStandardSmartseqCreation(unittest.TestCase):
    """Test creation and properties of standard SmartSeq3 protocol."""

    def test_create_standard_smartseq_v3(self):
        p = protocol.create(
            "standard_smartseq",
            3,
            annotations=pd.DataFrame(
                {
                    "sample_id": ["test"],
                }
            ),
        )
        self.assertIsInstance(p, protocol.ProtocolStandardSmartseq3)

    def test_standard_smartseq_properties(self):
        p = protocol.create(
            "standard_smartseq",
            3,
            annotations=pd.DataFrame(
                {
                    "sample_id": ["test"],
                }
            ),
        )
        self.assertFalse(p.has_umi)
        self.assertEqual(p.dedup_strategy, "keep_first")
        self.assertEqual(p.read_in_pair, "any")

    def test_standard_smartseq_both_strands(self):
        p = protocol.create(
            "standard_smartseq",
            3,
            annotations=pd.DataFrame(
                {
                    "sample_id": ["test"],
                }
            ),
        )
        self.assertTrue(p.check_strand_matches("+", "+"))
        self.assertTrue(p.check_strand_matches("-", "+"))
        self.assertTrue(p.check_strand_matches("+", "-"))
        self.assertTrue(p.check_strand_matches("-", "-"))

    def test_standard_smartseq_aliases(self):
        for name in ("standard_smartseq", "standard_smart-seq"):
            p = protocol.create(
                name,
                3,
                annotations=pd.DataFrame(
                    {
                        "sample_id": ["test"],
                    }
                ),
            )
            self.assertIsInstance(p, protocol.ProtocolStandardSmartseq3)

    def test_standard_smartseq_unsupported_version(self):
        with self.assertRaises(NotImplementedError):
            protocol.create(
                "standard_smartseq",
                2,
                annotations=pd.DataFrame({"sample_id": ["test"]}),
            )


class TestTruseqCreation(unittest.TestCase):
    """Test creation and properties of the TruSeq stranded bulk protocol."""

    @staticmethod
    def _make(version=1, **kwargs):
        return protocol.create(
            "truseq",
            version,
            annotations=pd.DataFrame({"sample_id": ["test"]}),
            **kwargs,
        )

    def test_create_truseq(self):
        self.assertIsInstance(self._make(), protocol.ProtocolTruseq)

    def test_truseq_aliases(self):
        for name in ("truseq", "truseq_stranded", "standard_truseq", "standard_bulk"):
            p = protocol.create(name, 1, annotations=pd.DataFrame({"sample_id": ["test"]}))
            self.assertIsInstance(p, protocol.ProtocolTruseq)

    def test_truseq_version_agnostic(self):
        # Bulk RNA-seq has no protocol version; any value resolves the same.
        for version in (1, 2, 99):
            self.assertIsInstance(self._make(version=version), protocol.ProtocolTruseq)

    def test_truseq_properties(self):
        p = self._make()
        self.assertFalse(p.has_umi)
        self.assertEqual(p.dedup_strategy, "keep_first")
        self.assertEqual(p.read_in_pair, "any")
        self.assertFalse(p._reads_have_batch_suffix)

    def test_truseq_default_strandedness_is_reverse(self):
        p = self._make()
        self.assertIsNone(p.strandedness)
        # Reverse: keep antisense (read strand differs from UTR), reject sense.
        self.assertTrue(p.check_strand_matches("-", "+"))
        self.assertTrue(p.check_strand_matches("+", "-"))
        self.assertFalse(p.check_strand_matches("+", "+"))
        self.assertFalse(p.check_strand_matches("-", "-"))

    def test_truseq_forward_strandedness(self):
        p = self._make(strandedness="forward")
        self.assertEqual(p.strandedness, "forward")
        self.assertTrue(p.check_strand_matches("+", "+"))
        self.assertFalse(p.check_strand_matches("-", "+"))

    def test_truseq_unstranded(self):
        p = self._make(strandedness="unstranded")
        self.assertEqual(p.strandedness, "unstranded")
        self.assertTrue(p.check_strand_matches("+", "+"))
        self.assertTrue(p.check_strand_matches("-", "+"))

    def test_truseq_strandedness_case_insensitive(self):
        self.assertEqual(self._make(strandedness="Reverse").strandedness, "reverse")

    def test_truseq_invalid_strandedness_raises(self):
        with self.assertRaises(ValueError):
            self._make(strandedness="nonsense")

    def test_other_protocols_accept_strandedness_kwarg(self):
        # strandedness is a universal kwarg; non-stranded protocols ignore it.
        p = protocol.create(
            "10x",
            3,
            annotations=pd.DataFrame({"barcode": ["AAAA"], "batch": [1]}),
            strandedness=None,
        )
        self.assertIsNone(p.strandedness)


class TestExistingProtocolDefaults(unittest.TestCase):
    """Existing protocols should return the original defaults."""

    def test_tenx3_defaults(self):
        p = protocol.create(
            "10x",
            3,
            annotations=pd.DataFrame({"sample": ["test"]}),
        )
        self.assertTrue(p.has_umi)
        self.assertEqual(p.dedup_strategy, "keep_first")
        self.assertEqual(p.read_in_pair, "first")

    def test_smartseq3_defaults(self):
        p = protocol.create(
            "smartseq",
            3,
            annotations=pd.DataFrame({"sample_id": ["test"]}),
        )
        self.assertTrue(p.has_umi)
        self.assertEqual(p.dedup_strategy, "keep_first")
        self.assertEqual(p.read_in_pair, "first")


class TestReadsBatchSuffixProperty(unittest.TestCase):
    """_reads_have_batch_suffix distinguishes CB-tag from sequence-based protocols."""

    def test_tenx3_no_suffix(self):
        p = protocol.create(
            "10x",
            3,
            annotations=pd.DataFrame({"sample": ["test"]}),
        )
        self.assertFalse(p._reads_have_batch_suffix)

    def test_tenx2_no_suffix(self):
        p = protocol.create(
            "10x",
            2,
            annotations=pd.DataFrame({"sample": ["test"]}),
        )
        self.assertFalse(p._reads_have_batch_suffix)

    def test_five_tenx_has_suffix(self):
        p = protocol.create(
            "5'10x",
            1,
            annotations=pd.DataFrame({"sample": ["test"]}),
        )
        self.assertTrue(p._reads_have_batch_suffix)

    def test_standard_tenx3_has_suffix(self):
        p = protocol.create(
            "standard_10x",
            3,
            annotations=pd.DataFrame({"sample": ["test"]}),
        )
        self.assertTrue(p._reads_have_batch_suffix)

    def test_standard_tenx2_has_suffix(self):
        p = protocol.create(
            "standard_10x",
            2,
            annotations=pd.DataFrame({"sample": ["test"]}),
        )
        self.assertTrue(p._reads_have_batch_suffix)

    def test_smartseq3_no_suffix(self):
        p = protocol.create(
            "smartseq",
            3,
            annotations=pd.DataFrame({"sample_id": ["test"]}),
        )
        self.assertFalse(p._reads_have_batch_suffix)

    def test_standard_smartseq3_no_suffix(self):
        p = protocol.create(
            "standard_smartseq",
            3,
            annotations=pd.DataFrame({"sample_id": ["test"]}),
        )
        self.assertFalse(p._reads_have_batch_suffix)


class TestBatchColumnDtypes(unittest.TestCase):
    """Batch columns load as pandas extension dtypes too: string columns default
    to ``StringDtype`` in pandas 3, and nullable integers are ``Int64``.
    numpy's dtype checks raise on those, so they must not be used here."""

    def _batches_range(self, batches):
        p = protocol.create(
            "10x",
            3,
            annotations=pd.DataFrame({"barcode": ["AAAA", "CCCC", "GGGG"], "batch": batches}),
            label_batches=False,
        )
        return list(p.batches_range)

    def test_object_strings_are_factorized(self):
        self.assertEqual(self._batches_range(["b1", "b1", "b2"]), ["1", "1", "2"])

    def test_string_dtype_is_factorized(self):
        batches = pd.array(["b1", "b1", "b2"], dtype="string")
        self.assertEqual(self._batches_range(batches), ["1", "1", "2"])

    def test_integers_are_kept(self):
        self.assertEqual(self._batches_range([3, 3, 7]), ["3", "3", "7"])

    def test_nullable_integers_are_kept(self):
        batches = pd.array([3, 3, 7], dtype="Int64")
        self.assertEqual(self._batches_range(batches), ["3", "3", "7"])


class TestProtocolArgumentErrors(unittest.TestCase):
    """Invalid protocol arguments raise errors that say what to pass instead."""

    def test_missing_annotations_raises_type_error(self):
        # Used to fail with an unrelated AttributeError on None.
        for platform, version in [("10x", 3), ("smartseq", 3), ("truseq", 1)]:
            with (
                self.subTest(platform=platform),
                self.assertRaisesRegex(TypeError, "requires annotations"),
            ):
                protocol.create(platform, version)

    def test_invalid_merge_method_lists_the_valid_ones(self):
        with self.assertRaisesRegex(ValueError, "expected one of union, intersection"):
            protocol.MergeMethod.from_str("average")

    def test_invalid_peak_calling_method_lists_the_valid_ones(self):
        with self.assertRaisesRegex(ValueError, "expected one of kde, bypass"):
            protocol.PeakCallingMethod.from_str("gmm")


class TestSmartseqWithoutAlignments(unittest.TestCase):
    """Without BAM paths there are no sample names to resolve."""

    def test_no_sample_names_and_no_sample_id_column_needed(self):
        # Used to fail looking for a sample_id column it had no use for.
        p = protocol.create("smartseq", 3, annotations=pd.DataFrame({"barcode": ["AAAAAA"]}))
        self.assertIsNone(p.sample_names)
        self.assertIsNone(p.sample_idx)


class TestProtocolSettingsFromText(unittest.TestCase):
    """Settings can arrive as text, from the CLI or from Python callers."""

    def setUp(self):
        self.annotations = pd.DataFrame({"barcode": ["AAAA", "CCCC"], "batch": [1, 2]})

    def test_merge_method_defaults_to_union(self):
        p = protocol.create("10x", 3, annotations=self.annotations, merge_method=None)
        self.assertEqual(p.merge_method, "union")

    def test_label_batches_accepts_yes_no_words(self):
        cases = {"yes": True, "True": True, "1": True, "no": False, "FALSE": False, "0": False}
        for text, expected in cases.items():
            with self.subTest(label_batches=text):
                p = protocol.create("10x", 3, annotations=self.annotations, label_batches=text)
                self.assertIs(p.label_batches, expected)

    def test_other_words_are_refused(self):
        with self.assertRaisesRegex(ValueError, "'maybe': expected true or false"):
            protocol.create("10x", 3, annotations=self.annotations, label_batches="maybe")

    def test_labelling_batches_needs_a_batch_column(self):
        with self.assertRaisesRegex(
            ValueError, "-L true labels each barcode with its batch, .* no batch column"
        ):
            protocol.create(
                "10x", 3, annotations=pd.DataFrame({"barcode": ["AAAA"]}), label_batches=True
            )

    def test_unsupported_version_of_capseq_readname_raises(self):
        with self.assertRaises(NotImplementedError):
            protocol.create(
                "smart-seq_cap-readname", 2, annotations=pd.DataFrame({"sample_id": ["S1"]})
            )


class TestSampleIdsOfBams(unittest.TestCase):
    """Bulk and CapSeq protocols find each annotated sample_id in the BAM paths."""

    def test_a_sample_id_found_in_two_bams_raises(self):
        with self.assertRaisesRegex(ValueError, "is in the paths of several BAM files"):
            protocol.create(
                "truseq",
                1,
                annotations=pd.DataFrame({"sample_id": ["S1"]}),
                alignments=["/data/S1/rep1.bam", "/data/S1/rep2.bam"],
            )

    def test_a_bam_path_with_two_sample_ids_raises(self):
        with self.assertRaisesRegex(
            ValueError,
            r"^/data/S1/rep1.bam holds several sample_ids of the annotations file "
            r"\(S1 and rep1\): give each sample an ID",
        ):
            protocol.create(
                "truseq",
                1,
                annotations=pd.DataFrame({"sample_id": ["S1", "rep1"]}),
                alignments=["/data/S1/rep1.bam"],
            )

    def test_a_sample_listed_twice_raises(self):
        with self.assertRaisesRegex(
            ValueError, "^The annotations file lists the sample_id S1 more than once: list"
        ):
            protocol.create(
                "truseq",
                1,
                annotations=pd.DataFrame({"sample_id": ["S1", "S1"]}),
                alignments=["/data/S1.bam"],
            )

    def test_a_missing_sample_id_column_says_what_is_needed(self):
        # Used to fail with a bare "index 0 is out of bounds".
        with self.assertRaisesRegex(
            ValueError, "has no sample_id column, which ProtocolTruseq needs"
        ):
            protocol.create(
                "truseq",
                1,
                annotations=pd.DataFrame({"name": ["S1"]}),
                alignments=["/data/S1.bam"],
            )

    def test_two_sample_id_columns_raise(self):
        with self.assertRaisesRegex(ValueError, "several sample_id columns"):
            protocol.create(
                "truseq",
                1,
                annotations=pd.DataFrame({"sample_id": ["S1"], "old_sample_id": ["S1"]}),
                alignments=["/data/S1.bam"],
            )

    def test_capseq_without_bams_has_no_sample_names(self):
        p = protocol.create("smart-seq_cap", 3, annotations=pd.DataFrame({"sample_id": ["S1"]}))
        self.assertIsNone(p.sample_names)


class TestReadIdentityWithoutTagsOrUmi(unittest.TestCase):
    """Reads that lack what a protocol identifies molecules by give no identity."""

    @staticmethod
    def _read(sequence, tags=()):
        a = pysam.AlignedSegment()
        a.query_name = "read"
        a.query_sequence = sequence
        a.tags = list(tags)
        return utr_mapping._PySamAdapter(a)

    def test_5prime_10x_read_without_cb_and_ub_tags(self):
        p = protocol.create("5prime10x", 1, annotations=pd.DataFrame({"sample": ["test"]}))
        self.assertTupleEqual(p.get_reads_identity(self._read("ACGT" * 10)), (None, None))
        tagged = self._read("ACGT" * 10, tags=[("CB", "AAAA-1"), ("UB", "UMI1")])
        self.assertTupleEqual(p.get_reads_identity(tagged), ("UMI1", "AAAA-1"))

    def test_capseq_read_without_the_umi_pattern(self):
        p = protocol.create("smart-seq_cap", 3, annotations=pd.DataFrame({"sample_id": ["S1"]}))
        read = self._read("ACGT" * 10)
        self.assertTupleEqual(p.get_reads_identity(read, bam_name="S1.bam"), (None, "S1.bam"))
        with_umi = self._read("ATTGCGCAATG" + "ACGTACGT" + "TTTT")
        self.assertTupleEqual(
            p.get_reads_identity(with_umi, bam_name="S1.bam"), ("ACGTACGT", "S1.bam")
        )


class TestPeakCallingSettings(unittest.TestCase):
    """The protocol's peak caller, which `run` uses, takes the KDE bandwidth and kernel."""

    def _create(self, platform, **kwargs):
        annotations = pd.DataFrame({"sample_id": ["test"]})
        return protocol.create(platform, 3, annotations=annotations, **kwargs)

    def test_the_kernel_reaches_the_peak_caller(self):
        # Smart-seq and CapSeq protocols pass the settings on to the base class.
        for platform in ("standard_10x", "smartseq", "smart-seq_cap"):
            with self.subTest(platform=platform):
                protocol_ = self._create(platform, kde_bandwidth=3, kde_kernel="linear")
                self.assertEqual(protocol_.kde_kernel, "linear")
                self.assertEqual(
                    protocol_.peak_calling.keywords, {"bandwidth": 3, "kernel": "linear"}
                )

    def test_the_gaussian_kernel_is_the_default(self):
        self.assertEqual(self._create("standard_10x").peak_calling.keywords["kernel"], "gaussian")

    def test_an_unknown_kernel_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown kernel 'box'"):
            self._create("standard_10x", kde_kernel="box")


class TestProtocolClass(unittest.TestCase):
    """protocol_class names the class that create makes, without making one."""

    def test_the_class_of_each_platform(self):
        annotations = pd.DataFrame({"sample_id": ["S1"]})
        for platform, version in [
            ("10x", 2),
            ("smartseq", 3),
            ("smart-seq_cap-readname", 3),
            ("5prime10x", 1),
            ("standard_smartseq", 3),
            ("bulk_pe", 1),
        ]:
            with self.subTest(platform=platform):
                made = protocol.create(platform, version, annotations=annotations)
                self.assertIs(type(made), protocol.protocol_class(platform, version))

    def test_unsupported_versions(self):
        with self.assertRaisesRegex(
            NotImplementedError, "5prime10x has no protocol version 2: give -v/--protocol-version 1"
        ):
            protocol.protocol_class("5prime10x", 2)

    def test_template_switching_oligos_of_the_five_prime_protocols(self):
        self.assertEqual(
            protocol.protocol_class("5prime10x", 1).template_switching_oligo, "TTTCTTATATGGG"
        )
        smart_seq3 = "AGAGACAGATTGCGCAATGNNNNNNNNGGG"
        for platform in ("smart-seq_cap", "smart-seq_cap-readname"):
            with self.subTest(platform=platform):
                tso = protocol.protocol_class(platform, 3).template_switching_oligo
                self.assertEqual(tso, smart_seq3)
        self.assertIsNone(protocol.protocol_class("10x", 3).template_switching_oligo)
        # Its adapters end in other bases than Smart-seq3's riboguanosines.
        self.assertIsNone(protocol.protocol_class("bulk_5prime", 1).template_switching_oligo)

    def test_every_platform_name_in_any_case(self):
        expected = {
            ("10X", 2): protocol.ProtocolTenx2,
            ("ten_x", 3): protocol.ProtocolTenx3,
            ("SmartSeq", 3): protocol.ProtocolSmartseq3,
            ("smartseq_cap", 3): protocol.ProtocolCapseqSmartseq3,
            ("5'10x", 1): protocol.ProtocolFiveTenx,
            ("standard_tenx", 2): protocol.ProtocolStandardTenx2,
            ("standard_smart-seq", 3): protocol.ProtocolStandardSmartseq3,
            ("standard_bulk", 7): protocol.ProtocolTruseq,  # bulk RNA-seq: any version
            ("unstranded_bulk_pe", 0): protocol.ProtocolBulkPe,
            ("Bulk-5prime", 2): protocol.ProtocolBulkFivePrime,
        }
        for (platform, version), protocol_class in expected.items():
            with self.subTest(platform=platform):
                self.assertIs(protocol.protocol_class(platform, version), protocol_class)
        with self.assertRaisesRegex(
            NotImplementedError, "Unknown protocol platform 'nanopore': expected one of 10x, "
        ):
            protocol.protocol_class("nanopore", 1)

    def test_the_utr_end_of_each_protocol(self):
        self.assertEqual(protocol.protocol_class("10x", 3).utr_end, "three_prime")
        self.assertEqual(protocol.protocol_class("truseq", 1).utr_end, "three_prime")
        self.assertEqual(protocol.protocol_class("5prime10x", 1).utr_end, "five_prime")
        self.assertEqual(protocol.protocol_class("smart-seq_cap", 3).utr_end, "five_prime")


class ProtocolNanopore(protocol.ProtocolStandardSmartseq3):
    """A protocol for the tests, as a plugin would add one: Smart-seq's, renamed."""


class TestAnAddedProtocol(unittest.TestCase):
    """Protocols added by name work as utrcalling's own."""

    def setUp(self):
        self.annotations = pd.DataFrame({"sample_id": ["S1"]})

    def test_a_protocol_for_any_version(self):
        protocol.PROTOCOLS.register("nanopore", ProtocolNanopore)
        self.addCleanup(protocol.PROTOCOLS.unregister, "nanopore")
        made = protocol.create("Nanopore", 4, annotations=self.annotations)
        self.assertIs(type(made), ProtocolNanopore)

    def test_a_protocol_per_version(self):
        protocol.PROTOCOLS.register("nanopore", {1: ProtocolNanopore})
        self.addCleanup(protocol.PROTOCOLS.unregister, "nanopore")
        self.assertIs(protocol.protocol_class("nanopore", 1), ProtocolNanopore)
        with self.assertRaisesRegex(NotImplementedError, "nanopore has no protocol version 2"):
            protocol.protocol_class("nanopore", 2)

    def test_unknown_platforms_list_the_added_ones_after_utrcallings_own(self):
        protocol.PROTOCOLS.register("nanopore", ProtocolNanopore)
        self.addCleanup(protocol.PROTOCOLS.unregister, "nanopore")
        self.assertEqual(protocol.platform_names()[:2], ["10x", "smartseq"])
        self.assertEqual(protocol.platform_names()[-2:], ["bulk_5prime", "nanopore"])
        with self.assertRaises(protocol.UnknownProtocolError) as refusal:
            protocol.create("11x", 3)
        self.assertIsInstance(refusal.exception, ValueError)  # a SettingsError
        self.assertTrue(str(refusal.exception).endswith("bulk_pe, bulk_5prime, nanopore."))

    def test_utrcallings_own_names_stay(self):
        with self.assertRaisesRegex(ValueError, "'10x' is utrcalling's own"):
            protocol.PROTOCOLS.register("10x", ProtocolNanopore)


if __name__ == "__main__":
    unittest.main(exit=False, verbosity=2, buffer=True)
    module_log.log_end_run("Finished testing")
