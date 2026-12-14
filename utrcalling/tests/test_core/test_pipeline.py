import os
import unittest
from pathlib import Path
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse

from utrcalling.core import core, module_log, protocol
from utrcalling.tests.test_data import (
    synthetic_annotations,
    synthetic_data_3tenx,
    synthetic_data_5smartseq,
    synthetic_data_5tenx,
    synthetic_data_standard_3smartseq,
    synthetic_data_standard_3tenx,
    synthetic_data_truseq,
)

# we change working dir to the base test dir so that relative paths are sane
os.chdir(str(Path(__file__).resolve().parents[1]))


class TestPrepareUtrReferenceRegionsSynthetic(unittest.TestCase):
    def setUp(self) -> None:
        gtf = synthetic_annotations.GtfEnsembl()
        with gtf:  # context manager so that the GtfMouse class cleans the file at the end
            self.regions = core.prepare_utr_reference_regions(
                gtf=gtf.file_path,
                feature="three_prime_utr",
                store=False,
            )

    def test_resulting_df(self):
        expected = pd.DataFrame(
            columns=[
                "chrom",
                "start",
                "end",
                "name",
                "score",
                "strand",
                "transcript_id",
                "gene_name",
            ],
            index=[
                "ENSMUSG4",
                "ENSMUSG5",
                "ENSMUSG1",
                "ENSMUSG1,ENSMUSG4",
                "ENSMUSG5_2",
                "ENSMUSG2",
                "ENSMUSG2_2",
                "ENSMUSG3",
            ],
            data=np.array(
                [
                    ["1", 500, 600, "ENSMUSG4", ".", "+", "ENSMUST6", "Test4"],
                    ["1", 500, 650, "ENSMUSG5", ".", "-", "ENSMUST7", "Test5"],
                    [
                        "1",
                        1000,
                        1100,
                        "ENSMUSG1",
                        ".",
                        "+",
                        "ENSMUST1,ENSMUST2",
                        "Test1",
                    ],
                    [
                        "1",
                        1150,
                        1350,
                        "ENSMUSG1,ENSMUSG4",
                        ".",
                        "+",
                        "ENSMUST1,ENSMUST2,ENSMUST6",
                        "Test1,Test4",
                    ],
                    ["1", 1200, 1300, "ENSMUSG5", ".", "-", "ENSMUST7", "Test5"],
                    [
                        "1",
                        2000,
                        2200,
                        "ENSMUSG2",
                        ".",
                        "-",
                        "ENSMUST3,ENSMUST4",
                        "Test2",
                    ],
                    ["1", 2400, 2600, "ENSMUSG2", ".", "-", "ENSMUST3", "Test2"],
                    ["1", 3000, 3200, "ENSMUSG3", ".", "+", "ENSMUST5", "Test3"],
                ]
            ),
        )
        expected.index.name = "utr_name"
        for i in range(1, 3):
            expected.isetitem(i, expected.iloc[:, i].astype("int64"))

        pd.testing.assert_frame_equal(
            self.regions,
            expected,
        )


class TestMapAlignedReads(unittest.TestCase):
    def setUp(self) -> None:
        utr_regions = pd.read_parquet("./test_data/test_UTR_reference.parquet")
        protocol_ = protocol.create(
            platform="10x", version=2, annotations="./test_data/vivo_anno.csv"
        )

        # The old and young libraries are batches 1 and 2 in vivo_anno.csv.
        alignments = [
            "./test_data/test_UTRoldNSCgenome_bwt2_102_sort.bam",
            "./test_data/test_UTRyoungNSCgenome_bwt2_102_sort.bam",
        ]
        self.alignments_n = len(alignments)
        self.read_mappings = core.map_aligned_reads(alignments, utr_regions, protocol_, store=False)

        # Plus strand, 1-based start 122746631. The two young R1 alignments
        # both end at 122748096, whereas one old R1 is duplicated.
        self.true_results_5804 = [
            {
                "observation_id": [
                    "GATGAAACATTAACCG-1",
                    "TGCGCAGAGTCCATAC-1",
                    "GCTGGGTGTACGCACC-1",
                ],
                "utr_size": [1468, 1458, 1466],
            },
            {
                "observation_id": ["AGACGTTAGTTGCAGG-2", "GGCGACTGTAGCAAAT-2"],
                "utr_size": [1465, 1465],
            },
        ]

    def test_length(self):
        self.assertEqual(len(self.read_mappings), self.alignments_n)

    def test_read_mappings(self):
        for i in range(self.alignments_n):
            with self.subTest(i=i):
                utr_data = self.read_mappings[i][
                    self.read_mappings[i]["utr_name"] == "ENSMUSG00000005804"
                ]
                result = {
                    "observation_id": utr_data["observation_id"].tolist(),
                    "utr_size": utr_data["utr_size"].tolist(),
                }
                self.assertDictEqual(result, self.true_results_5804[i])


class TestCallPeaksSmartseq3Minimal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        utr_regions = {
            "utr_name": ["UTR1", "UTR1-1", "UTR2", "UTR3", "UTR4"],
            "chrom": [1, 1, 1, 1, 1],
            "start": [14190, 16400, 184700, 628000, 1200000],
            "end": [14500, 16600, 184900, 630000, 1200500],
            "name": ["UTR1", "UTR1", "UTR2", "UTR3", "UTR4"],
            "score": [0.0] * 5,
            "strand": ["+", "-", "-", "+", "-"],
            "transcript_id": ["UTR1_t", "UTR1_t", "UTR2_t", "UTR3_t", "UTR4_t"],
            "gene_name": ["Gene1", "Gene1", "Gene1", "Gene2", "Gene3"],
        }
        cls.utr_regions = pd.DataFrame(utr_regions).set_index("utr_name")
        cls.alignments = ["./test_data/smartseq3_test_sorted_AS-740066-LR-59119.bam"]
        annotations = pd.read_csv("./test_data/smartseq3_anno.csv")
        cls.annotations = annotations.query("Sample_ID=='AS-740066-LR-59119'")
        cls.annotations = cls.annotations.drop_duplicates(subset=["Sample_Barcode"])

        # objects for testing without label_batches
        cls.protocol_ = protocol.create(
            platform="smartseq",
            version=3,
            label_batches=False,
            annotations=cls.annotations,
            alignments=cls.alignments,
        )
        cls.mapped = core.map_aligned_reads(
            alignments=cls.alignments,
            utr_regions=cls.utr_regions,
            protocol=cls.protocol_,
            store=False,
        )
        cls.filtered_nolabel, cls.ref_subset_nolabel = core.filter_mapped_reads(
            utr_sizes_counts=cls.mapped,
            utr_reference_regions=cls.utr_regions,
            protocol=cls.protocol_,
        )
        cls.results_nolabel = core.call_peaks(
            filtered_reads=cls.filtered_nolabel,
            utr_reference_subset=cls.ref_subset_nolabel,
            protocol=cls.protocol_,
        )
        # objects for testing with label_batches
        cls.protocol_label = protocol.create(
            platform="smartseq",
            version=3,
            label_batches=True,
            annotations=cls.annotations,
            alignments=cls.alignments,
        )
        cls.mapped_label = core.map_aligned_reads(
            alignments=cls.alignments,
            utr_regions=cls.utr_regions,
            protocol=cls.protocol_label,
            store=False,
        )
        cls.filtered_label, cls.ref_subset_label = core.filter_mapped_reads(
            utr_sizes_counts=cls.mapped_label,
            utr_reference_regions=cls.utr_regions,
            protocol=cls.protocol_label,
        )
        cls.results_label = core.call_peaks(
            filtered_reads=cls.filtered_label,
            utr_reference_subset=cls.ref_subset_label,
            protocol=cls.protocol_label,
        )


class TestCallPeaksSmartseq3LabelMinimal(TestCallPeaksSmartseq3Minimal):
    def test_is_anndata(self):
        self.assertIsInstance(self.results_label, ad.AnnData)

    def test_shape_anndata(self):
        self.assertTupleEqual(self.results_label.shape, (1, 2))

    def test_utr_sizes(self):
        self.assertListEqual(self.results_label.var.utr_size.to_list(), [223, 158])

    def test_barcode(self):
        self.assertEqual(self.results_label.obs_names[0], "CACTGT-1")

    def test_utr_names(self):
        self.assertListEqual(self.results_label.var_names.to_list(), ["Gene1_1-223", "Gene1_2-158"])


class TestCallPeaksSmartseq3NoLabelMinimal(TestCallPeaksSmartseq3Minimal):
    def test_is_anndata(self):
        self.assertIsInstance(self.results_nolabel, ad.AnnData)

    def test_shape_anndata(self):
        self.assertTupleEqual(self.results_nolabel.shape, (1, 2))

    def test_utr_sizes(self):
        self.assertListEqual(self.results_nolabel.var.utr_size.to_list(), [223, 158])

    def test_barcode(self):
        self.assertEqual(self.results_nolabel.obs_names[0], "CACTGT")

    def test_utr_names(self):
        self.assertListEqual(
            self.results_nolabel.var_names.to_list(), ["Gene1_1-223", "Gene1_2-158"]
        )


class TestCallPeaksSmartseq3NoBarcodeMinimal(TestCallPeaksSmartseq3Minimal):
    def setUp(self) -> None:
        self.annotations = self.annotations.drop("Sample_Barcode", axis=1)
        self.protocol_ = protocol.create(
            platform="smartseq",
            version=3,
            label_batches=False,
            annotations=self.annotations,
            alignments=self.alignments,
        )
        self.mapped = core.map_aligned_reads(
            alignments=self.alignments,
            utr_regions=self.utr_regions,
            protocol=self.protocol_,
            store=False,
        )
        self.filtered, self.ref_subset = core.filter_mapped_reads(
            utr_sizes_counts=self.mapped,
            utr_reference_regions=self.utr_regions,
            protocol=self.protocol_,
        )
        self.results = core.call_peaks(
            filtered_reads=self.filtered,
            utr_reference_subset=self.ref_subset,
            protocol=self.protocol_,
        )

    def test_is_anndata(self):
        self.assertIsInstance(self.results, ad.AnnData)

    def test_shape_anndata(self):
        self.assertTupleEqual(self.results.shape, (1, 2))

    def test_utr_sizes(self):
        self.assertListEqual(self.results.var.utr_size.to_list(), [223, 158])

    def test_utr_names(self):
        self.assertListEqual(self.results.var_names.to_list(), ["Gene1_1-223", "Gene1_2-158"])


# ---------------------------------------------------------------------------
# 4.2: End-to-end pipeline tests for additional protocols
# ---------------------------------------------------------------------------

# Shared UTR regions used across synthetic pipeline tests
_SYNTHETIC_UTR_REGIONS_3PRIME = {
    "utr_name": ["UTR1", "UTR2", "UTR3"],
    "chrom": [1, 1, 16],
    "start": [3102600, 172196728, 91270659],
    "end": [3102750, 172196828, 91271933],
    "name": ["UTR1", "UTR2", "UTR3"],
    "strand": ["+", "-", "+"],
    "transcript_id": ["UTR1_t", "UTR2_t", "UTR3_t"],
    "gene_name": ["Gene1", "Gene2", "Gene3"],
    "score": [0.0] * 3,
}

_SYNTHETIC_UTR_REGIONS_5TENX = {
    "utr_name": ["UTR1", "UTR2", "UTR3"],
    "chrom": [1, 1, 16],
    "start": [3102600, 172196719, 91270659],
    "end": [3102750, 172196828, 91271933],
    "name": ["UTR1", "UTR2", "UTR3"],
    "strand": ["-", "+", "-"],
    "transcript_id": ["UTR1_t", "UTR2_t", "UTR3_t"],
    "gene_name": ["Gene1", "Gene2", "Gene3"],
    "score": [0.0] * 3,
}

_SYNTHETIC_UTR_REGIONS_5SMARTSEQ = {
    "utr_name": ["UTR1", "UTR2", "UTR2-1", "UTR3", "UTR4"],
    "chrom": [1, 1, 1, 1, 1],
    "start": [3102600, 3340260, 3154500, 3536770, 4846300],
    "end": [3102750, 3340670, 3154600, 3536840, 4846300],
    "name": ["UTR1", "UTR2", "UTR2", "UTR3", "UTR4"],
    "score": [0.0] * 5,
    "strand": ["+", "-", "+", "+", "+"],
    "transcript_id": ["UTR1_t", "UTR2_t", "UTR2_t", "UTR3_t", "UTR4_t"],
    "gene_name": ["Gene1", "Gene1", "Gene1", "Gene2", "Gene3"],
}

# Minimal annotations without barcode columns (no barcode filtering)
_ANNOTATIONS_NO_BARCODES = pd.DataFrame({"sample": ["test"]})


class TestPipeline3TenxV3Synthetic(unittest.TestCase):
    """End-to-end pipeline test: 3' 10x v3 with synthetic BAM data."""

    @classmethod
    def setUpClass(cls):
        cls.utr_regions = pd.DataFrame(_SYNTHETIC_UTR_REGIONS_3PRIME).set_index("utr_name")
        cls._data = synthetic_data_3tenx.Bam()
        cls._data.enter()

        protocol_ = protocol.create(
            platform="10x",
            version=3,
            alignments=cls._data.alignment,
            annotations=_ANNOTATIONS_NO_BARCODES,
        )
        mapped = core.map_aligned_reads(
            alignments=cls._data.alignment,
            utr_regions=cls.utr_regions,
            protocol=protocol_,
            store=False,
        )
        cls.filtered, cls.ref_subset = core.filter_mapped_reads(
            utr_sizes_counts=mapped,
            utr_reference_regions=cls.utr_regions,
            protocol=protocol_,
        )
        cls.results = core.call_peaks(
            filtered_reads=cls.filtered,
            utr_reference_subset=cls.ref_subset,
            protocol=protocol_,
        )

    @classmethod
    def tearDownClass(cls):
        cls._data.__exit__(None, None, None)

    def test_is_anndata(self):
        self.assertIsInstance(self.results, ad.AnnData)

    def test_nonempty(self):
        self.assertGreater(self.results.shape[0], 0)
        self.assertGreater(self.results.shape[1], 0)

    def test_sparse_matrix(self):
        self.assertTrue(scipy.sparse.issparse(self.results.X))

    def test_var_has_utr_size(self):
        self.assertIn("utr_size", self.results.var.columns)

    def test_shape(self):
        self.assertTupleEqual(self.results.shape, (2, 2))


class TestPipeline3TenxV2Synthetic(unittest.TestCase):
    """End-to-end pipeline test: 3' 10x v2 with synthetic BAM data."""

    @classmethod
    def setUpClass(cls):
        cls.utr_regions = pd.DataFrame(_SYNTHETIC_UTR_REGIONS_3PRIME).set_index("utr_name")
        cls._data = synthetic_data_3tenx.Bam()
        cls._data.enter()

        protocol_ = protocol.create(
            platform="10x",
            version=2,
            alignments=cls._data.alignment,
            annotations=_ANNOTATIONS_NO_BARCODES,
        )
        mapped = core.map_aligned_reads(
            alignments=cls._data.alignment,
            utr_regions=cls.utr_regions,
            protocol=protocol_,
            store=False,
        )
        cls.filtered, cls.ref_subset = core.filter_mapped_reads(
            utr_sizes_counts=mapped,
            utr_reference_regions=cls.utr_regions,
            protocol=protocol_,
        )
        cls.results = core.call_peaks(
            filtered_reads=cls.filtered,
            utr_reference_subset=cls.ref_subset,
            protocol=protocol_,
        )

    @classmethod
    def tearDownClass(cls):
        cls._data.__exit__(None, None, None)

    def test_is_anndata(self):
        self.assertIsInstance(self.results, ad.AnnData)

    def test_nonempty(self):
        self.assertGreater(self.results.shape[0], 0)
        self.assertGreater(self.results.shape[1], 0)

    def test_sparse_matrix(self):
        self.assertTrue(scipy.sparse.issparse(self.results.X))

    def test_shape(self):
        self.assertTupleEqual(self.results.shape, (2, 2))


class TestPipeline5TenxSynthetic(unittest.TestCase):
    """End-to-end pipeline test: 5' 10x v1 with synthetic BAM data."""

    @classmethod
    def setUpClass(cls):
        cls.utr_regions = pd.DataFrame(_SYNTHETIC_UTR_REGIONS_5TENX).set_index("utr_name")
        cls._data = synthetic_data_5tenx.Bam()
        cls._data.enter()

        protocol_ = protocol.create(
            platform="5prime10x",
            version=1,
            alignments=cls._data.alignment,
            annotations=_ANNOTATIONS_NO_BARCODES,
        )
        mapped = core.map_aligned_reads(
            alignments=cls._data.alignment,
            utr_regions=cls.utr_regions,
            protocol=protocol_,
            store=False,
        )
        cls.filtered, cls.ref_subset = core.filter_mapped_reads(
            utr_sizes_counts=mapped,
            utr_reference_regions=cls.utr_regions,
            protocol=protocol_,
        )
        cls.results = core.call_peaks(
            filtered_reads=cls.filtered,
            utr_reference_subset=cls.ref_subset,
            protocol=protocol_,
        )

    @classmethod
    def tearDownClass(cls):
        cls._data.__exit__(None, None, None)

    def test_is_anndata(self):
        self.assertIsInstance(self.results, ad.AnnData)

    def test_nonempty(self):
        self.assertGreater(self.results.shape[0], 0)
        self.assertGreater(self.results.shape[1], 0)

    def test_sparse_matrix(self):
        self.assertTrue(scipy.sparse.issparse(self.results.X))


class TestPipeline5CapseqSynthetic(unittest.TestCase):
    """End-to-end pipeline test: 5' CapSeq SmartSeq3 with synthetic BAM data."""

    @classmethod
    def setUpClass(cls):
        cls.utr_regions = pd.DataFrame(_SYNTHETIC_UTR_REGIONS_5SMARTSEQ).set_index("utr_name")
        cls._data = synthetic_data_5smartseq.Bam()
        cls._data.enter()

        # CapSeq uses BAM path as observation ID, so annotations must not have
        # a barcode column (barcode filtering would fail on path vs barcode length)
        annotations = pd.read_csv("./test_data/smartseq3_anno.csv")
        annotations = annotations.drop("Sample_Barcode", axis=1)
        protocol_ = protocol.create(
            platform="smart-seq_cap",
            version=3,
            alignments=cls._data.alignment,
            annotations=annotations,
        )
        mapped = core.map_aligned_reads(
            alignments=cls._data.alignment,
            utr_regions=cls.utr_regions,
            protocol=protocol_,
            store=False,
        )
        cls.filtered, cls.ref_subset = core.filter_mapped_reads(
            utr_sizes_counts=mapped,
            utr_reference_regions=cls.utr_regions,
            protocol=protocol_,
        )
        cls.results = core.call_peaks(
            filtered_reads=cls.filtered,
            utr_reference_subset=cls.ref_subset,
            protocol=protocol_,
        )

    @classmethod
    def tearDownClass(cls):
        cls._data.__exit__(None, None, None)

    def test_is_anndata(self):
        self.assertIsInstance(self.results, ad.AnnData)

    def test_nonempty(self):
        self.assertGreater(self.results.shape[0], 0)
        self.assertGreater(self.results.shape[1], 0)

    def test_sparse_matrix(self):
        self.assertTrue(scipy.sparse.issparse(self.results.X))


# ---------------------------------------------------------------------------
# 4.4: dtype preservation tests
# ---------------------------------------------------------------------------


class TestDtypePreservationSmartseq3(TestCallPeaksSmartseq3Minimal):
    """Verify that intermediate DataFrames use canonical dtypes."""

    def test_mapped_utr_size_dtype(self):
        self.assertEqual(self.mapped.dtypes["utr_size"], np.int32)

    def test_mapped_utr_name_is_categorical(self):
        self.assertIsInstance(self.mapped.dtypes["utr_name"], pd.CategoricalDtype)

    def test_mapped_observation_id_is_categorical(self):
        self.assertIsInstance(self.mapped.dtypes["observation_id"], pd.CategoricalDtype)

    def test_filtered_utr_size_dtype(self):
        self.assertEqual(self.filtered_nolabel.dtypes["utr_size"], np.int32)

    def test_filtered_utr_name_is_categorical(self):
        self.assertIsInstance(self.filtered_nolabel.dtypes["utr_name"], pd.CategoricalDtype)

    def test_anndata_x_is_numeric(self):
        # anndata may convert int32 to float32; verify it's a valid numeric type
        self.assertTrue(np.issubdtype(self.results_nolabel.X.dtype, np.number))


# ---------------------------------------------------------------------------
# 4.5: Determinism tests
# ---------------------------------------------------------------------------


class TestPipelineDeterminism(unittest.TestCase):
    """Verify that running the pipeline twice produces identical results."""

    @classmethod
    def setUpClass(cls):
        utr_regions = {
            "utr_name": ["UTR1", "UTR1-1", "UTR2", "UTR3", "UTR4"],
            "chrom": [1, 1, 1, 1, 1],
            "start": [14190, 16400, 184700, 628000, 1200000],
            "end": [14500, 16600, 184900, 630000, 1200500],
            "name": ["UTR1", "UTR1", "UTR2", "UTR3", "UTR4"],
            "score": [0.0] * 5,
            "strand": ["+", "-", "-", "+", "-"],
            "transcript_id": ["UTR1_t", "UTR1_t", "UTR2_t", "UTR3_t", "UTR4_t"],
            "gene_name": ["Gene1", "Gene1", "Gene1", "Gene2", "Gene3"],
        }
        utr_regions = pd.DataFrame(utr_regions).set_index("utr_name")
        alignments = ["./test_data/smartseq3_test_sorted_AS-740066-LR-59119.bam"]
        annotations = pd.read_csv("./test_data/smartseq3_anno.csv")
        annotations = annotations.query("Sample_ID=='AS-740066-LR-59119'")
        annotations = annotations.drop_duplicates(subset=["Sample_Barcode"])

        # Run the full pipeline twice
        runs = []
        for _ in range(2):
            protocol_ = protocol.create(
                platform="smartseq",
                version=3,
                label_batches=False,
                annotations=annotations,
                alignments=alignments,
            )
            mapped = core.map_aligned_reads(
                alignments=alignments,
                utr_regions=utr_regions,
                protocol=protocol_,
                store=False,
            )
            filtered, ref_subset = core.filter_mapped_reads(
                utr_sizes_counts=mapped,
                utr_reference_regions=utr_regions,
                protocol=protocol_,
            )
            result = core.call_peaks(
                filtered_reads=filtered,
                utr_reference_subset=ref_subset,
                protocol=protocol_,
            )
            runs.append(result)

        cls.run1 = runs[0]
        cls.run2 = runs[1]

    def test_same_shape(self):
        self.assertTupleEqual(self.run1.shape, self.run2.shape)

    def test_same_var_names(self):
        self.assertListEqual(self.run1.var_names.tolist(), self.run2.var_names.tolist())

    def test_same_obs_names(self):
        self.assertListEqual(self.run1.obs_names.tolist(), self.run2.obs_names.tolist())

    def test_same_count_matrix(self):
        diff = self.run1.X - self.run2.X
        self.assertEqual(diff.nnz, 0)

    def test_same_var_utr_sizes(self):
        self.assertListEqual(self.run1.var.utr_size.to_list(), self.run2.var.utr_size.to_list())


class TestPipelineStandard3TenxV3Synthetic(unittest.TestCase):
    """End-to-end pipeline test: standard 3' 10x v3 with Cell Ranger-style BAM."""

    @classmethod
    def setUpClass(cls):
        cls.utr_regions = pd.DataFrame(_SYNTHETIC_UTR_REGIONS_3PRIME).set_index("utr_name")
        cls._data = synthetic_data_standard_3tenx.Bam()
        cls._data.enter()

        protocol_ = protocol.create(
            platform="standard_10x",
            version=3,
            alignments=cls._data.alignment,
            annotations=_ANNOTATIONS_NO_BARCODES,
        )
        mapped = core.map_aligned_reads(
            alignments=cls._data.alignment,
            utr_regions=cls.utr_regions,
            protocol=protocol_,
            store=False,
        )
        cls.filtered, cls.ref_subset = core.filter_mapped_reads(
            utr_sizes_counts=mapped,
            utr_reference_regions=cls.utr_regions,
            protocol=protocol_,
        )
        cls.results = core.call_peaks(
            filtered_reads=cls.filtered,
            utr_reference_subset=cls.ref_subset,
            protocol=protocol_,
        )

    @classmethod
    def tearDownClass(cls):
        cls._data.__exit__(None, None, None)

    def test_is_anndata(self):
        self.assertIsInstance(self.results, ad.AnnData)

    def test_nonempty(self):
        self.assertGreater(self.results.shape[0], 0)
        self.assertGreater(self.results.shape[1], 0)

    def test_sparse_matrix(self):
        self.assertTrue(scipy.sparse.issparse(self.results.X))

    def test_var_has_utr_size(self):
        self.assertIn("utr_size", self.results.var.columns)

    def test_shape(self):
        # 2 cells (AAACCCAAGAAACACT-1, TTTGGGTTCAACGTTT-1) x some peaks
        self.assertEqual(self.results.shape[0], 2)


class TestPipelineStandard3TenxV2Synthetic(unittest.TestCase):
    """End-to-end pipeline test: standard 3' 10x v2 (should match v3 for Cell Ranger)."""

    @classmethod
    def setUpClass(cls):
        cls.utr_regions = pd.DataFrame(_SYNTHETIC_UTR_REGIONS_3PRIME).set_index("utr_name")
        cls._data = synthetic_data_standard_3tenx.Bam()
        cls._data.enter()

        protocol_ = protocol.create(
            platform="standard_10x",
            version=2,
            alignments=cls._data.alignment,
            annotations=_ANNOTATIONS_NO_BARCODES,
        )
        mapped = core.map_aligned_reads(
            alignments=cls._data.alignment,
            utr_regions=cls.utr_regions,
            protocol=protocol_,
            store=False,
        )
        cls.filtered, cls.ref_subset = core.filter_mapped_reads(
            utr_sizes_counts=mapped,
            utr_reference_regions=cls.utr_regions,
            protocol=protocol_,
        )
        cls.results = core.call_peaks(
            filtered_reads=cls.filtered,
            utr_reference_subset=cls.ref_subset,
            protocol=protocol_,
        )

    @classmethod
    def tearDownClass(cls):
        cls._data.__exit__(None, None, None)

    def test_is_anndata(self):
        self.assertIsInstance(self.results, ad.AnnData)

    def test_nonempty(self):
        self.assertGreater(self.results.shape[0], 0)

    def test_sparse_matrix(self):
        self.assertTrue(scipy.sparse.issparse(self.results.X))


class TestPipelineStandard3SmartseqSynthetic(unittest.TestCase):
    """End-to-end pipeline test: standard SmartSeq3 with internal reads."""

    @classmethod
    def setUpClass(cls):
        cls.utr_regions = pd.DataFrame(_SYNTHETIC_UTR_REGIONS_3PRIME).set_index("utr_name")
        cls._data = synthetic_data_standard_3smartseq.Bam()
        cls._data.enter()

        protocol_ = protocol.create(
            platform="standard_smartseq",
            version=3,
            alignments=cls._data.alignment,
            annotations=pd.DataFrame(
                {
                    "sample_id": ["test_sample"],
                }
            ),
        )
        mapped = core.map_aligned_reads(
            alignments=cls._data.alignment,
            utr_regions=cls.utr_regions,
            protocol=protocol_,
            store=False,
        )
        cls.filtered, cls.ref_subset = core.filter_mapped_reads(
            utr_sizes_counts=mapped,
            utr_reference_regions=cls.utr_regions,
            protocol=protocol_,
        )
        cls.results = core.call_peaks(
            filtered_reads=cls.filtered,
            utr_reference_subset=cls.ref_subset,
            protocol=protocol_,
        )

    @classmethod
    def tearDownClass(cls):
        cls._data.__exit__(None, None, None)

    def test_is_anndata(self):
        self.assertIsInstance(self.results, ad.AnnData)

    def test_nonempty(self):
        self.assertGreater(self.results.shape[0], 0)
        self.assertGreater(self.results.shape[1], 0)

    def test_sparse_matrix(self):
        self.assertTrue(scipy.sparse.issparse(self.results.X))

    def test_var_has_utr_size(self):
        self.assertIn("utr_size", self.results.var.columns)

    def test_single_observation(self):
        """Standard SmartSeq3: one BAM = one cell = one observation."""
        self.assertEqual(self.results.shape[0], 1)


class TestPipelineTruseqSynthetic(unittest.TestCase):
    """End-to-end pipeline test: TruSeq stranded bulk RNA-seq, two samples."""

    @classmethod
    def setUpClass(cls):
        cls.utr_regions = pd.DataFrame(_SYNTHETIC_UTR_REGIONS_3PRIME).set_index("utr_name")
        cls._data1 = synthetic_data_truseq.Bam()
        cls._data2 = synthetic_data_truseq.Bam()
        cls._data1.enter()
        cls._data2.enter()
        cls.alignments = [cls._data1.alignment, cls._data2.alignment]
        # sample_id matches each temp BAM stem so obs resolve to friendly names.
        cls.sample_ids = [Path(a).stem for a in cls.alignments]

        protocol_ = protocol.create(
            platform="truseq",
            version=1,
            alignments=cls.alignments,
            annotations=pd.DataFrame({"sample_id": cls.sample_ids}),
        )
        mapped = core.map_aligned_reads(
            alignments=cls.alignments,
            utr_regions=cls.utr_regions,
            protocol=protocol_,
            store=False,
        )
        merged = core.merge_samples_utr_sizes(
            utr_sizes_counts=mapped, protocol=protocol_, store=False
        )
        cls.filtered, cls.ref_subset = core.filter_mapped_reads(
            utr_sizes_counts=merged,
            utr_reference_regions=cls.utr_regions,
            protocol=protocol_,
        )
        cls.results = core.call_peaks(
            filtered_reads=cls.filtered,
            utr_reference_subset=cls.ref_subset,
            protocol=protocol_,
        )

    @classmethod
    def tearDownClass(cls):
        cls._data1.__exit__(None, None, None)
        cls._data2.__exit__(None, None, None)

    def test_is_anndata(self):
        self.assertIsInstance(self.results, ad.AnnData)

    def test_sparse_matrix(self):
        self.assertTrue(scipy.sparse.issparse(self.results.X))

    def test_var_has_utr_size(self):
        self.assertIn("utr_size", self.results.var.columns)

    def test_two_observations_named_by_sample_id(self):
        """Two BAMs -> two observations named by their annotation sample_id."""
        self.assertEqual(self.results.shape[0], 2)
        self.assertEqual(sorted(self.results.obs_names.tolist()), sorted(self.sample_ids))

    def test_only_antisense_utrs_present(self):
        """Reverse-stranded: only the antisense-covered UTRs (UTR2/UTR3)."""
        utrs = set(self.results.var.utr_name.astype(str))
        self.assertTrue(utrs <= {"UTR2", "UTR3"})


# ---------------------------------------------------------------------------
# 5: Regression tests for batch index resolution
# ---------------------------------------------------------------------------


class TestMergeUtrsPerFeature(unittest.TestCase):
    """Summarization levels: UTR (as mapped) or gene; nothing else exists."""

    def setUp(self):
        self.regions = pd.DataFrame(
            {
                "chrom": ["1", "1"],
                "start": [100, 300],
                "end": [200, 350],
                "name": ["G1", "G1"],
                "score": [0, 0],
                "strand": ["+", "+"],
                "transcript_id": ["T1", "T2"],
                "gene_name": ["Gene1", "Gene1"],
            },
            index=pd.Index(["G1", "G1_2"], name="utr_name"),
        )
        self.reads = pd.DataFrame(
            {
                "utr_name": pd.Categorical(["G1", "G1_2"]),
                "observation_id": pd.Categorical(["c1", "c1"]),
                "utr_size": np.array([10, 20], dtype=np.int32),
            }
        )

    def test_utr_level_leaves_the_data_as_mapped(self):
        regions, reads = core.merge_utrs_per_feature(self.regions, self.reads, level="UTR")
        self.assertIs(regions, self.regions)
        self.assertIs(reads, self.reads)

    def test_gene_level_joins_the_utrs_of_a_gene(self):
        regions, reads = core.merge_utrs_per_feature(self.regions, self.reads, level="gene")
        self.assertListEqual(list(regions.index), ["G1"])
        self.assertListEqual(reads.utr_size.tolist(), [10, 121])

    def test_other_levels_raise(self):
        # "transcript" was offered by the CLI but silently gave UTR-level output.
        with self.assertRaisesRegex(ValueError, "transcript"):
            core.merge_utrs_per_feature(self.regions, self.reads, level="transcript")


class TestBatchNumbersOfSeveralBams(unittest.TestCase):
    """Each BAM's reads are labelled with a batch number when mapping several BAMs."""

    def _batch_numbers(self, n_jobs=None, **protocol_attributes):
        attributes = dict(
            sample_idx=None, label_batches=False, batches_range=None, read_in_pair="first"
        )
        attributes.update(protocol_attributes)
        protocol_ = mock.Mock(**attributes)
        type(protocol_)._reads_have_batch_suffix = mock.PropertyMock(return_value=False)
        with (
            mock.patch.object(core, "JOBLIB_DEFAULT_BACKEND", "sequential"),
            mock.patch.object(core.utr_mapping, "map_reads_to_utr") as map_one_bam,
        ):
            core._map_multiple_bams(["a.bam", "b.bam"], {}, protocol_, n_jobs=n_jobs)
        return [call.kwargs["batch_idx"] for call in map_one_bam.call_args_list]

    def test_bams_are_numbered_in_order_by_default(self):
        self.assertListEqual(self._batch_numbers(), ["1", "2"])

    def test_samples_resolved_from_the_annotations_give_their_numbers(self):
        numbers = self._batch_numbers(sample_idx={"a.bam": "4", "b.bam": "9"})
        self.assertListEqual(numbers, ["4", "9"])

    def test_one_annotated_batch_per_bam_gives_the_annotated_batches(self):
        numbers = self._batch_numbers(label_batches=True, batches_range=["3", "7"])
        self.assertListEqual(numbers, ["3", "7"])

    def test_zero_cores_means_all_cores_but_one(self):
        # `--cores 0` crashed with several BAMs: joblib refuses n_jobs=0.
        self.assertListEqual(self._batch_numbers(n_jobs=0), ["1", "2"])


class TestResolveBatchIdx(unittest.TestCase):
    """Unit tests for _resolve_batch_idx — the single-BAM batch index resolver."""

    def _make_protocol(self, **overrides):
        """Create a minimal mock protocol with controllable attributes."""
        defaults = dict(
            sample_idx=None,
            label_batches=False,
            batches_range=None,
            _reads_have_batch_suffix=False,
        )
        defaults.update(overrides)

        class _MockProtocol:
            pass

        p = _MockProtocol()
        for k, v in defaults.items():
            setattr(p, k, v)
        return p

    def test_sample_idx_set(self):
        """When sample_idx maps the alignment, return the mapped value."""
        p = self._make_protocol(sample_idx={"/path/to.bam": "3"})
        result = core._resolve_batch_idx("/path/to.bam", p)
        self.assertEqual(result, "3")

    def test_sample_idx_none_label_true_returns_first_batch(self):
        """Fallback: use batches_range[0] when sample_idx is None."""
        p = self._make_protocol(
            label_batches=True,
            batches_range=pd.Series(["1"]),
        )
        result = core._resolve_batch_idx("/any.bam", p)
        self.assertEqual(result, "1")

    def test_sample_idx_none_label_true_nonstandard_batch(self):
        """batches_range with non-'1' values should be respected."""
        p = self._make_protocol(
            label_batches=True,
            batches_range=pd.Series(["5"]),
        )
        result = core._resolve_batch_idx("/any.bam", p)
        self.assertEqual(result, "5")

    def test_reads_have_suffix_skips_fallback(self):
        """CB-tag protocols must NOT get a batch_idx to avoid double-suffixing."""
        p = self._make_protocol(
            label_batches=True,
            batches_range=pd.Series(["1"]),
            _reads_have_batch_suffix=True,
        )
        result = core._resolve_batch_idx("/any.bam", p)
        self.assertIsNone(result)

    def test_label_false_returns_none(self):
        p = self._make_protocol(
            label_batches=False,
            batches_range=pd.Series(["1"]),
        )
        result = core._resolve_batch_idx("/any.bam", p)
        self.assertIsNone(result)

    def test_no_batches_range_returns_none(self):
        p = self._make_protocol(label_batches=True, batches_range=None)
        result = core._resolve_batch_idx("/any.bam", p)
        self.assertIsNone(result)


class TestPipeline3TenxV3WithBarcodeWhitelist(unittest.TestCase):
    """Regression: single-BAM 10x v3 with label_batches=True + barcode whitelist.

    Before the fix, _resolve_batch_idx returned None for 10x protocols
    (sample_idx was never set), so read observation_ids were raw barcodes
    while the whitelist had '-1' suffixes — causing all reads to be dropped
    during barcode filtering.
    """

    # Raw 16 bp barcodes extracted from the first-in-pair reads in the
    # synthetic 10x BAM (first 16 bp of query_sequence for reads a1, b1, c1).
    _BARCODES = ("ACTGTAGCCGAATTTA", "GACTCTCCACAATGAA", "AGCCGAATTTAACTGG")

    @classmethod
    def setUpClass(cls):
        cls.utr_regions = pd.DataFrame(_SYNTHETIC_UTR_REGIONS_3PRIME).set_index("utr_name")
        cls._data = synthetic_data_3tenx.Bam()
        cls._data.enter()

        cls.annotations = pd.DataFrame(
            {
                "barcode": cls._BARCODES,
                "batch_number": [1, 1, 1],
            }
        )

        cls.protocol_ = protocol.create(
            platform="10x",
            version=3,
            alignments=cls._data.alignment,
            annotations=cls.annotations,
            label_batches=True,
        )

        mapped = core.map_aligned_reads(
            alignments=cls._data.alignment,
            utr_regions=cls.utr_regions,
            protocol=cls.protocol_,
            store=False,
        )
        cls.filtered, cls.ref_subset = core.filter_mapped_reads(
            utr_sizes_counts=mapped,
            utr_reference_regions=cls.utr_regions,
            protocol=cls.protocol_,
        )

    @classmethod
    def tearDownClass(cls):
        cls._data.__exit__(None, None, None)

    def test_filtered_not_empty(self):
        """The critical regression: reads must survive barcode filtering."""
        self.assertGreater(len(self.filtered), 0)

    def test_observation_ids_have_batch_suffix(self):
        """Every observation ID should end with '-1' (the batch suffix)."""
        for obs_id in self.filtered["observation_id"].unique():
            self.assertTrue(
                obs_id.endswith("-1"),
                f"observation_id '{obs_id}' missing batch suffix",
            )

    def test_observation_ids_in_whitelist(self):
        """All observation IDs should be present in the protocol whitelist."""
        obs_ids = set(self.filtered["observation_id"].unique())
        whitelist = set(self.protocol_.barcode_whitelist)
        self.assertTrue(obs_ids.issubset(whitelist))

    def test_whitelist_has_batch_suffix(self):
        """Sanity: whitelist barcodes should have '-1' suffix."""
        for bc in self.protocol_.barcode_whitelist:
            self.assertTrue(bc.endswith("-1"), f"whitelist '{bc}' missing suffix")


if __name__ == "__main__":
    unittest.main(exit=False, verbosity=2, buffer=True)
    module_log.log_end_run("Finished testing")
