"""UTR regions that reach past their annotated distal ends (``--extend-utrs``)."""

import contextlib
import gzip
import io
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import pysam
import scipy.sparse

from utrcalling.core import (
    anndata_processing,
    core,
    helpers,
    peak_calling_anndata,
    protocol,
    utr_extension,
    utr_mapping,
    utr_reference,
)
from utrcalling.core.utr_extension import Extension

os.chdir(str(Path(__file__).resolve().parents[0]))

CHROMOSOME_LENGTH = 100_000


def _line(feature, start, end, strand, gene, transcript=None, chrom="1"):
    """A GTF line on *chrom*, with the gene's name in lower case."""
    attributes = f'gene_id "{gene}"; '
    if transcript is not None:
        attributes += f'transcript_id "{transcript}"; '
    attributes += f'gene_name "{gene.lower()}";'
    return f"{chrom}\ttest\t{feature}\t{start}\t{end}\t.\t{strand}\t.\t{attributes}\n"


# 5' UTRs, each a case of where an extension of 500 nt stops.
FIVE_PRIME_GTF = "".join(
    [
        # A (+) stops before the exon of Z, another gene upstream: at 651.
        _line("exon", 600, 650, "+", "Z", "TZ1"),
        _line("exon", 1000, 1200, "+", "A", "TA1"),
        _line("five_prime_utr", 1000, 1100, "+", "A", "TA1"),
        # B (-) reaches 5600, or stops before C on the other strand when both count.
        _line("exon", 4900, 5100, "-", "B", "TB1"),
        _line("five_prime_utr", 5000, 5100, "-", "B", "TB1"),
        _line("exon", 5300, 5400, "+", "C", "TC1"),
        # D (+) runs through the exon of its own non-coding isoform, to 9500.
        _line("exon", 9000, 9800, "+", "D", "TD2"),
        _line("exon", 10000, 10200, "+", "D", "TD1"),
        _line("five_prime_utr", 10000, 10100, "+", "D", "TD1"),
        # E's isoforms: E (TE2's 5' end) reaches 19200, E_2 (TE1's) stops before
        # E, and E_3 starts at a splice site, inside TE1: it stays.
        _line("exon", 19700, 19750, "+", "E", "TE2"),
        _line("five_prime_utr", 19700, 19750, "+", "E", "TE2"),
        _line("exon", 20000, 20050, "+", "E", "TE1"),
        _line("five_prime_utr", 20000, 20050, "+", "E", "TE1"),
        _line("exon", 20200, 20400, "+", "E", "TE1"),
        _line("five_prime_utr", 20200, 20220, "+", "E", "TE1"),
        # K's two isoforms overlap and merge; the region extends from TK1's 5' end.
        _line("exon", 50000, 50300, "+", "K", "TK1"),
        _line("five_prime_utr", 50000, 50100, "+", "K", "TK1"),
        _line("exon", 50050, 50300, "+", "K", "TK2"),
        _line("five_prime_utr", 50050, 50150, "+", "K", "TK2"),
        # Q (+) runs through an exon of its own isoform that covers its 5' end.
        _line("exon", 11800, 12050, "+", "Q", "TQ2"),
        _line("exon", 12000, 12200, "+", "Q", "TQ1"),
        _line("five_prime_utr", 12000, 12100, "+", "Q", "TQ1"),
        # M (+) touches the exon of N: it cannot extend.
        _line("exon", 59900, 59999, "+", "N", "TN1"),
        _line("exon", 60000, 60300, "+", "M", "TM1"),
        _line("five_prime_utr", 60000, 60100, "+", "M", "TM1"),
        # F (+) stops at the chromosome's start, G (-) at its end.
        _line("exon", 100, 300, "+", "F", "TF1"),
        _line("five_prime_utr", 100, 150, "+", "F", "TF1"),
        _line("exon", 99700, 99900, "-", "G", "TG1"),
        _line("five_prime_utr", 99800, 99900, "-", "G", "TG1"),
    ]
)

# 3' UTRs: H (+) runs through an exon of its own isoform and stops before the
# exon of I; J (-) extends from its start; L's first region ends at a splice
# site, inside TL1; R (+) touches the exon of T; V (-) ends at the
# chromosome's first base.
THREE_PRIME_GTF = "".join(
    [
        _line("exon", 1, 200, "-", "V", "TV1"),
        _line("three_prime_utr", 1, 80, "-", "V", "TV1"),
        _line("exon", 29800, 30500, "+", "H", "TH1"),
        _line("three_prime_utr", 30000, 30500, "+", "H", "TH1"),
        _line("exon", 30600, 30700, "+", "H", "TH2"),
        _line("exon", 30800, 30900, "+", "I", "TI1"),
        _line("exon", 50000, 50100, "+", "R", "TR1"),
        _line("three_prime_utr", 50050, 50100, "+", "R", "TR1"),
        _line("exon", 50101, 50200, "+", "T", "TT1"),
        _line("exon", 40000, 40500, "-", "J", "TJ1"),
        _line("three_prime_utr", 40000, 40300, "-", "J", "TJ1"),
        _line("exon", 70000, 70100, "+", "L", "TL1"),
        _line("three_prime_utr", 70050, 70100, "+", "L", "TL1"),
        _line("exon", 70300, 70500, "+", "L", "TL1"),
        _line("three_prime_utr", 70300, 70500, "+", "L", "TL1"),
    ]
)


class _Gtf(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def _reference(self, text, feature, extension=None, noncoding=None):
        path = self.tmp / "annotation.gtf"
        path.write_text(text)
        return core.prepare_utr_reference_regions(
            str(path), feature, extension=extension, noncoding=noncoding
        )


class TestExtendRegions(_Gtf):
    def _five_prime(self, **kwargs):
        extension = Extension(
            500, "five_prime", chromosome_lengths={"1": CHROMOSOME_LENGTH}, **kwargs
        )
        return self._reference(FIVE_PRIME_GTF, "five_prime_utr", extension)

    def test_where_the_5_prime_ends_stop(self):
        regions = self._five_prime()
        expected = {
            "A": (651, 1100, 349),  # before Z's exon
            "B": (5000, 5600, 500),  # - strand: past its end; C is on the other strand
            "D": (9500, 10100, 500),  # through its own gene's exon
            "E": (19200, 19750, 500),
            "E_2": (19751, 20050, 249),  # before E, another region of its gene
            "E_3": (20200, 20220, 0),  # starts at a splice site
            "K": (49500, 50150, 500),  # merged isoforms, from TK1's 5' end
            "Q": (11500, 12100, 500),  # through its own exon
            "M": (60000, 60100, 0),  # touches N
            "F": (1, 150, 99),  # the chromosome's start
            "G": (99800, 100_000, 100),  # the chromosome's end
        }
        for name, (start, end, added) in expected.items():
            with self.subTest(utr=name):
                row = regions.loc[name]
                self.assertEqual((row.start, row.end, row.extension), (start, end, added))
        self.assertEqual(regions.loc["K", "transcript_id"], "TK1,TK2")

    def test_the_annotated_regions_stay_the_same(self):
        annotated = self._reference(FIVE_PRIME_GTF, "five_prime_utr")
        extended = self._five_prime()
        self.assertListEqual(list(extended.index), list(annotated.index))
        self.assertListEqual(
            list(extended.columns), [*annotated.columns, "extension", "annotated_max_size"]
        )
        lower = extended.strand == "+"  # 5' ends: the start on +, the end on -
        np.testing.assert_array_equal(
            np.where(lower, extended.start + extended.extension, extended.start),
            annotated.start,
        )
        np.testing.assert_array_equal(
            np.where(lower, extended.end, extended.end - extended.extension), annotated.end
        )
        self.assertNotIn("utr_reference", annotated.attrs)
        self.assertEqual(
            extended.attrs["utr_reference"],
            {"extend_utrs": 500, "extension_gap": 20, "utr_end": "five_prime"},
        )

    def test_genes_on_the_other_strand_stop_protocols_that_count_both(self):
        regions = self._five_prime(both_strands=True)
        self.assertEqual(regions.loc["B", "end"], 5299)  # before C's exon on +
        self.assertEqual(regions.loc["B", "extension"], 199)
        self.assertEqual(regions.loc["A", "extension"], 349)

    def test_without_chromosome_lengths_the_end_is_open(self):
        extension = Extension(500, "five_prime")
        regions = self._reference(FIVE_PRIME_GTF, "five_prime_utr", extension)
        self.assertEqual(regions.loc["G", "end"], 100_400)

    def test_where_the_3_prime_ends_stop(self):
        extension = Extension(500, "three_prime", gap=None)
        regions = self._reference(THREE_PRIME_GTF, "three_prime_utr", extension)
        expected = {
            "V": (1, 80, 0),  # the chromosome's first base
            # Through its own exon, stopping immediately before I's.
            "H": (30000, 30799, 299),
            "J": (39500, 40300, 500),  # - strand: the 3' end is the start
            "R": (50050, 50100, 0),  # touches T
            "L": (70050, 70100, 0),  # ends at a splice site
            "L_2": (70300, 71000, 500),
        }
        for name, (start, end, added) in expected.items():
            with self.subTest(utr=name):
                row = regions.loc[name]
                self.assertEqual((row.start, row.end, row.extension), (start, end, added))
        self.assertEqual(
            regions.attrs["utr_reference"],
            {"extend_utrs": 500, "extension_gap": "none", "utr_end": "three_prime"},
        )

    def test_convergent_extensions_share_the_room_between_them(self):
        # A (+) and B (-) end 399 nt apart; C (-) lies inside A, on the other strand.
        text = "".join(
            [
                _line("exon", 1000, 2000, "+", "A", "TA1"),
                _line("three_prime_utr", 1500, 2000, "+", "A", "TA1"),
                _line("exon", 1600, 1800, "-", "C", "TC1"),
                _line("three_prime_utr", 1600, 1700, "-", "C", "TC1"),
                _line("exon", 2400, 3200, "-", "B", "TB1"),
                _line("three_prime_utr", 2400, 2900, "-", "B", "TB1"),
                # F and G (+) grow the same way: F keeps its 500 nt.
                _line("exon", 4000, 4100, "+", "F", "TF1"),
                _line("three_prime_utr", 4000, 4100, "+", "F", "TF1"),
                _line("exon", 6000, 6100, "+", "G", "TG1"),
                _line("three_prime_utr", 6000, 6100, "+", "G", "TG1"),
            ]
        )
        stranded = self._reference(text, "three_prime_utr", Extension(500, "three_prime"))
        self.assertEqual((stranded.loc["A", "end"], stranded.loc["B", "start"]), (2500, 1900))
        both = self._reference(
            text, "three_prime_utr", Extension(500, "three_prime", both_strands=True)
        )
        # Each takes half of the 399 nt.
        self.assertEqual((both.loc["A", "end"], both.loc["A", "extension"]), (2199, 199))
        self.assertEqual((both.loc["B", "start"], both.loc["B", "extension"]), (2200, 200))
        self.assertEqual(both.loc["C", "extension"], 0)  # inside A
        self.assertEqual(both.loc["F", "extension"], 500)
        five = self._reference(
            text.replace("three_prime_utr", "five_prime_utr"),
            "five_prime_utr",
            Extension(500, "five_prime", both_strands=True),
        )
        # 5' ends grow away from each other here: nothing to share.
        self.assertEqual((five.loc["A", "start"], five.loc["B", "end"]), (1000, 3400))

    def test_a_utr_at_the_chromosome_end_stays(self):
        extension = Extension(500, "three_prime", chromosome_lengths={"1": 70500})
        regions = self._reference(THREE_PRIME_GTF, "three_prime_utr", extension)
        self.assertEqual((regions.loc["L_2", "end"], regions.loc["L_2", "extension"]), (70500, 0))

    def test_the_extension_survives_storage(self):
        regions = self._five_prime()
        path = self.tmp / "utr_reference_regions.parquet"
        regions.to_parquet(path)
        stored = helpers.load_annotations(str(path))
        pd.testing.assert_frame_equal(stored, regions)
        self.assertEqual(stored.attrs["utr_reference"], regions.attrs["utr_reference"])

    def test_transcripts_without_an_id_are_not_extended(self):
        text = FIVE_PRIME_GTF.replace('transcript_id "TF1"; ', "")
        regions = self._reference(text, "five_prime_utr", Extension(500, "five_prime"))
        self.assertEqual(regions.loc["F", "extension"], 0)
        self.assertEqual(regions.loc["A", "extension"], 349)

    def test_settings_are_checked(self):
        with self.assertRaisesRegex(ValueError, "give 1 nt or more"):
            Extension(0, "five_prime")
        with self.assertRaisesRegex(ValueError, "expected three_prime or five_prime"):
            Extension(10, "middle")
        with self.assertRaisesRegex(ValueError, "or none"):
            Extension(10, "five_prime", gap=0)

    def test_chromosome_lengths_of_a_bam(self):
        bam = self.tmp / "s.bam"
        header = {"HD": {"VN": "1.0"}, "SQ": [{"SN": "1", "LN": 500}, {"SN": "2", "LN": 70}]}
        with pysam.AlignmentFile(str(bam), "wb", header=header):
            pass
        self.assertEqual(utr_extension.chromosome_lengths(str(bam)), {"1": 500, "2": 70})


def _noncoding_line(start, end, strand, gene, transcript, biotype):
    """An exon of a non-coding transcript, in Ensembl's attributes."""
    return (
        f"1\ttest\texon\t{start}\t{end}\t.\t{strand}\t.\t"
        f'gene_id "{gene}"; transcript_id "{transcript}"; gene_name "{gene.lower()}"; '
        f'transcript_biotype "{biotype}";\n'
    )


# A coding gene A (+, 5'UTR 1000-1100, 3'UTR 1250-1300), lncRNA genes L (+, two isoforms whose
# first exons overlap; last exon 3500-3600) and O (+, its first exon inside
# A's exon), a lncRNA P on - (first exon 8000-8100, its 5' end at 8100) and a
# snoRNA S.
NONCODING_GTF = "".join(
    [
        _line("exon", 1000, 1300, "+", "A", "TA1"),
        _line("five_prime_utr", 1000, 1100, "+", "A", "TA1"),
        _line("three_prime_utr", 1250, 1300, "+", "A", "TA1"),
        _noncoding_line(3000, 3100, "+", "L", "TL1", "lncRNA"),
        _noncoding_line(3500, 3600, "+", "L", "TL1", "lncRNA"),
        _noncoding_line(2950, 3050, "+", "L", "TL2", "lncRNA"),
        _noncoding_line(3500, 3550, "+", "L", "TL2", "lncRNA"),
        _noncoding_line(1200, 1250, "+", "O", "TO1", "lncRNA"),
        _noncoding_line(1600, 1700, "+", "O", "TO1", "lncRNA"),
        _noncoding_line(7000, 7100, "-", "P", "TP1", "lncRNA"),
        _noncoding_line(8000, 8100, "-", "P", "TP1", "lncRNA"),
        _noncoding_line(6000, 6080, "+", "S", "TS1", "snoRNA"),
    ]
)


class TestNoncodingGenes(_Gtf):
    def _reference(self, feature="five_prime_utr", utr_end="five_prime", **kwargs):
        noncoding = utr_reference.Noncoding(utr_end=utr_end, **kwargs)
        return super()._reference(NONCODING_GTF, feature, noncoding=noncoding)

    def test_first_exons_of_lncrnas_for_5_prime_data(self):
        regions = self._reference()
        self.assertListEqual(list(regions.index), ["A", "L", "P"])
        # L: the first exons of both isoforms, merged; P (-): its exon at the 5' end.
        coordinates = regions[["start", "end", "strand"]].to_dict("index")
        self.assertEqual(coordinates["L"], {"start": 2950, "end": 3100, "strand": "+"})
        self.assertEqual(coordinates["P"], {"start": 8000, "end": 8100, "strand": "-"})
        self.assertEqual(regions.loc["L", "transcript_id"], "TL1,TL2")
        self.assertEqual(regions.loc["L", "gene_name"], "l")
        self.assertListEqual(regions.noncoding.tolist(), [False, True, True])
        self.assertEqual(
            regions.attrs["utr_reference"],
            {"noncoding_biotypes": ["lncRNA"], "utr_end": "five_prime"},
        )

    def test_last_exons_for_3_prime_data(self):
        regions = self._reference("three_prime_utr", "three_prime")
        # O's first exon overlaps A's exon, but its last exon does not; P (-) ends at 7000.
        coordinates = regions[["start", "end"]].to_dict("index")
        self.assertEqual(
            coordinates,
            {
                "A": {"start": 1250, "end": 1300},
                "O": {"start": 1600, "end": 1700},
                "L": {"start": 3500, "end": 3600},
                "P": {"start": 7000, "end": 7100},
            },
        )
        self.assertListEqual(list(regions.index), ["A", "O", "L", "P"])

    def test_other_biotypes(self):
        regions = self._reference(biotypes=("snoRNA", "lncRNA"))
        self.assertListEqual(list(regions.index), ["A", "L", "S", "P"])
        self.assertEqual(
            regions.attrs["utr_reference"],
            {"noncoding_biotypes": ["snoRNA", "lncRNA"], "utr_end": "five_prime"},
        )

    def test_with_an_extension(self):
        path = self.tmp / "annotation.gtf"
        path.write_text(NONCODING_GTF)
        regions = core.prepare_utr_reference_regions(
            str(path),
            "five_prime_utr",
            extension=Extension(300, "five_prime"),
            noncoding=utr_reference.Noncoding(utr_end="five_prime"),
        )
        # L and A reach 300 nt upstream of their 5' ends, P (-) 300 nt past its end.
        self.assertEqual(regions.loc["L", "start"], 2650)
        self.assertEqual(regions.loc["P", "end"], 8400)
        self.assertEqual(regions.loc["A", "start"], 700)
        self.assertEqual(
            regions.attrs["utr_reference"],
            {
                "extend_utrs": 300,
                "extension_gap": 20,
                "noncoding_biotypes": ["lncRNA"],
                "utr_end": "five_prime",
            },
        )

    def test_biotypes_missing_from_the_annotation(self):
        with self.assertLogs("utrcalling", "WARNING") as logs:
            regions = self._reference(biotypes=("antisense",))
        self.assertListEqual(list(regions.index), ["A"])
        self.assertIn("No transcripts of the biotypes antisense", "\n".join(logs.output))

    def test_settings_are_checked(self):
        with self.assertRaisesRegex(ValueError, "expected three_prime or five_prime"):
            utr_reference.Noncoding(utr_end="middle")
        with self.assertRaisesRegex(ValueError, "at least one biotype"):
            utr_reference.Noncoding(utr_end="five_prime", biotypes=())


class TestReadExons(_Gtf):
    def test_with_transcripts(self):
        text = _noncoding_line(10, 20, "+", "L", "TL1", "lncRNA") + (
            '1\tx\texon\t30\t40\t.\t-\t.\tgene_id "G"; transcript_type "snRNA";\n'
        )
        path = self.tmp / "a.gtf"
        path.write_text(text)
        exons = utr_reference.read_exons(str(path), transcripts=True)
        self.assertListEqual(exons.transcript_id.tolist(), ["TL1", ""])
        self.assertListEqual(exons.biotype.tolist(), ["lncRNA", "snRNA"])  # Ensembl, GENCODE
        self.assertListEqual(exons.gene_name.tolist(), ["l", ""])
        self.assertListEqual(
            list(utr_reference.read_exons(str(path)).columns), list(exons.columns[:5])
        )

    def test_plain_and_gzipped(self):
        text = (
            "#!genome-build GRCm39\n"
            + _line("exon", 10, 20, "+", "G1", "T1")
            + _line("five_prime_utr", 10, 15, "+", "G1", "T1")
            + '2\tx\texon\t5\t8\t.\t-\t.\ttranscript_id "T2"; gene_id G2;\n'
            + '3\tx\texon\t1\t2\t.\t.\t.\ttranscript_id "T3";\n'
            + '3\tx\tgene\t1\t2\t.\t.\t.\tgene_id "x\texon\t";\n'
        )
        plain = self.tmp / "a.gtf"
        plain.write_text(text)
        zipped = self.tmp / "a.gtf.gz"
        with gzip.open(zipped, "wt") as out:
            out.write(text)
        expected = pd.DataFrame(
            {
                "seqname": ["1", "2", "3"],
                "start": np.array([10, 5, 1], dtype=np.int64),
                "end": np.array([20, 8, 2], dtype=np.int64),
                "strand": ["+", "-", "."],
                "gene_id": ["G1", "G2", ""],
            }
        )
        pd.testing.assert_frame_equal(utr_reference.read_exons(str(plain)), expected)
        pd.testing.assert_frame_equal(utr_reference.read_exons(str(zipped)), expected)

    def test_same_as_read_gtf(self):
        exons = utr_reference.read_exons("./test_data/test_mus_musculus_GRCm38_102.gtf")
        full = utr_reference.read_gtf("./test_data/test_mus_musculus_GRCm38_102.gtf", "exon")
        self.assertGreater(len(exons), 0)
        pd.testing.assert_frame_equal(
            exons, full[["seqname", "start", "end", "strand", "gene_id"]].reset_index(drop=True)
        )


def _regions():
    """Four UTRs, three of them extended by 100 nt, for 3' protocols."""
    return pd.DataFrame(
        {
            "chrom": "1",
            "start": [1000, 5000, 8000, 9000],
            "end": [1599, 5599, 8099, 9299],
            "strand": ["+", "-", "+", "+"],
            "extension": [100, 100, 0, 100],
        },
        index=pd.Index(["U1", "U2", "U3", "U4"], name="utr_name"),
    )


def _molecules(rows):
    """Flat molecules from (utr_name, observation_id, utr_size) rows."""
    utrs, observations, sizes = zip(*rows, strict=True)
    return pd.DataFrame(
        {
            "utr_name": pd.Categorical(utrs),
            "observation_id": pd.Categorical(observations),
            "utr_size": np.array(sizes, dtype=np.int32),
        }
    )


class TestStopAtEnds(unittest.TestCase):
    # U1 (+, 500 nt annotated): ends 5, 20 and 45 nt past it: the 25 nt gap stops it at 20.
    # U2 (-, 500 nt annotated): its only end past it is 30 nt away: no extension.
    ROWS = (
        ("U1", "a", 10),
        ("U1", "a", 499),
        ("U1", "a", 504),
        ("U1", "b", 519),
        ("U1", "b", 544),
        ("U1", "a", 559),
        ("U2", "a", 499),
        ("U2", "b", 529),
        ("U3", "a", 50),
        ("U4", "a", 150),
    )

    def test_the_ends_past_a_gap_are_left_out(self):
        kept, regions = utr_extension.stop_at_ends(
            _molecules(self.ROWS), _regions(), "three_prime", gap=20
        )
        self.assertListEqual(
            list(zip(kept.utr_name, kept.utr_size, strict=True)),
            [
                ("U1", 10),
                ("U1", 499),
                ("U1", 504),
                ("U1", 519),
                ("U2", 499),
                ("U3", 50),
                ("U4", 150),
            ],
        )
        self.assertListEqual(regions.extension.tolist(), [20, 0, 0, 0])
        # 3' ends: the end shrinks on +, the start on -.
        self.assertListEqual(regions.start.tolist(), [1000, 5100, 8000, 9000])
        self.assertListEqual(regions.end.tolist(), [1519, 5599, 8099, 9199])

    def test_a_wider_gap_reaches_further(self):
        kept, regions = utr_extension.stop_at_ends(
            _molecules(self.ROWS), _regions(), "three_prime", gap=30
        )
        self.assertListEqual(regions.extension.tolist(), [60, 30, 0, 0])
        self.assertEqual(len(kept), len(self.ROWS))

    def test_the_ends_of_all_observations_count_together(self):
        rows = [("U1", "a", 514), ("U1", "b", 529)]  # 15 then 30 nt past: only pooled
        _, regions = utr_extension.stop_at_ends(_molecules(rows), _regions(), "three_prime", 20)
        self.assertEqual(regions.loc["U1", "extension"], 30)
        _, alone = utr_extension.stop_at_ends(_molecules(rows[1:]), _regions(), "three_prime", 20)
        self.assertEqual(alone.loc["U1", "extension"], 0)

    def test_5_prime_ends_move_the_other_coordinate(self):
        _, regions = utr_extension.stop_at_ends(
            _molecules([("U1", "a", 510)]), _regions(), "five_prime", gap=20
        )
        self.assertEqual((regions.loc["U1", "start"], regions.loc["U1", "end"]), (1090, 1599))
        self.assertEqual((regions.loc["U2", "start"], regions.loc["U2", "end"]), (5000, 5499))

    def test_utrs_that_the_reference_lacks(self):
        with self.assertRaisesRegex(ValueError, "the UTR reference lacks \\(X1"):
            utr_extension.stop_at_ends(
                _molecules([("U1", "a", 10), ("X1", "a", 5)]), _regions(), "three_prime", 20
            )

    def test_clamping_protocols_place_the_ends_past_the_stop_at_it(self):
        kept, regions = utr_extension.stop_at_ends(
            _molecules(self.ROWS), _regions(), "three_prime", gap=20, clamp=True
        )
        self.assertEqual(len(kept), len(self.ROWS))
        self.assertListEqual(
            kept.utr_size.tolist(), [10, 499, 504, 519, 519, 519, 499, 499, 50, 150]
        )
        self.assertEqual(kept.utr_size.dtype, np.int32)
        self.assertEqual(regions.loc["U1", "extension"], 20)


class TestMoleculesWithReadsInsideTheUtr(unittest.TestCase):
    """Protocols with one molecule per UMI and UTR: what its reads inside the annotated UTR give."""

    def test_stop_falls_back_on_them(self):
        molecules = _molecules([("U1", "a", 559), ("U1", "b", 569), ("U1", "a", 504)])
        molecules[utr_extension.ANNOTATED_SIZE] = np.array([120, -1, 504], dtype=np.int32)
        kept, regions = utr_extension.stop_at_ends(molecules, _regions(), "three_prime", gap=20)
        # The stop is 5 nt past the UTR: the first molecule falls back on its
        # reads inside the UTR, the second has none and is left out.
        self.assertEqual(regions.loc["U1", "extension"], 5)
        self.assertListEqual(kept.utr_size.tolist(), [120, 504])
        self.assertEqual(kept.utr_size.dtype, np.int32)
        self.assertNotIn(utr_extension.ANNOTATED_SIZE, kept.columns)

    def _batch(self, platform, annotated_size, extended=True, **kwargs):
        """The read loop on reads of three UMIs, with an extended 5' UTR (+, 0-based 900-1100)."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        bam = tmp / "S1.bam"
        reads = [
            ("r1_AAAAAAAA", 950),  # size 150: in the extension (annotated up to 100)
            ("r2_AAAAAAAA", 1050),  # size 50
            ("r3_AAAAAAAA", 1070),  # size 30
            ("r4_CCCCCCCC", 960),  # size 140, no read inside
            ("r5_GGGGGGGG", 1080),  # size 20
        ]
        header = {"HD": {"VN": "1.0", "SO": "coordinate"}, "SQ": [{"SN": "1", "LN": 3000}]}
        with pysam.AlignmentFile(str(bam), "wb", header=header) as out:
            for name, start in sorted(reads, key=lambda read: read[1]):
                out.write(_read1(name, start))
        pysam.index(str(bam))
        protocol_ = protocol.create(
            platform,
            3,
            annotations=pd.DataFrame({"sample_id": ["S1"]}),
            alignments=str(bam),
            **kwargs,
        )
        interval = utr_mapping._IntervalData(
            "1", 900, 1100, "+", annotated_size=annotated_size, extended=extended
        )
        result = utr_mapping._process_interval_batch(
            str(bam), [("U", interval)], protocol_, protocol_.read_in_pair, None
        )
        return result[2], result[5]

    def test_keep_first(self):
        sizes, annotated = self._batch("smart-seq_cap-readname", annotated_size=100)
        self.assertListEqual(sizes, [150, 140, 20])  # the first read of each UMI
        self.assertListEqual(annotated, [50, -1, 20])  # its first read inside the UTR

    def test_keep_max(self):
        sizes, annotated = self._batch(
            "smart-seq_cap-readname", annotated_size=100, dedup_strategy="keep_max"
        )
        self.assertListEqual(sizes, [150, 140, 20])
        self.assertListEqual(annotated, [50, -1, 20])  # its longest read inside the UTR

    def test_parallel_and_sequential_paths_agree(self):
        # 60 extended UTRs, more than the 50 above which intervals are mapped in
        # parallel: a UMI with reads in the extension and inside, one only past it.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        bam = tmp / "S1.bam"
        intervals, reads = {}, []
        for number in range(60):
            start = 1_000 + 1_000 * number
            intervals[f"U{number}"] = utr_mapping._IntervalData(
                "1", start, start + 500, "+", annotated_size=400, extended=True
            )
            reads += [
                (f"a{number}_AAAAAAAA", start + 50),  # size 450, past the annotated UTR
                (f"b{number}_AAAAAAAA", start + 300 + number),  # inside
                (f"c{number}_CCCCCCCC", start + 20),  # only past it
            ]
        header = {"HD": {"VN": "1.0", "SO": "coordinate"}, "SQ": [{"SN": "1", "LN": 70_000}]}
        with pysam.AlignmentFile(str(bam), "wb", header=header) as out:
            for name, start in sorted(reads, key=lambda read: read[1]):
                out.write(_read1(name, start))
        pysam.index(str(bam))
        protocol_ = protocol.create(
            "smart-seq_cap-readname",
            3,
            annotations=pd.DataFrame({"sample_id": ["S1"]}),
            alignments=str(bam),
        )
        mapped = {
            parallel: utr_mapping.map_reads_to_utr(
                str(bam), intervals, protocol_, parallel=parallel, n_jobs=2
            )
            for parallel in (True, False)
        }
        pd.testing.assert_frame_equal(mapped[True], mapped[False])
        annotated = mapped[True][utr_extension.ANNOTATED_SIZE]
        self.assertEqual(annotated.dtype, np.int32)
        self.assertListEqual(sorted(set(annotated[annotated >= 0] + 0)), list(range(141, 201)))
        self.assertEqual((annotated == -1).sum(), 60)

    def test_utrs_that_are_not_extended_keep_their_sizes(self):
        sizes, annotated = self._batch("smart-seq_cap-readname", annotated_size=200, extended=False)
        self.assertListEqual(annotated, sizes)

    def test_only_protocols_with_one_molecule_per_umi(self):
        _, annotated = self._batch("bulk_5prime", annotated_size=100)
        self.assertIsNone(annotated)  # one molecule per UMI and 5' end
        _, annotated = self._batch("smart-seq_cap-readname", annotated_size=None)
        self.assertIsNone(annotated)  # the UTRs are not extended


class TestSitesInExtensions(unittest.TestCase):
    def _var(self):
        # U: 600 nt, of which 100 nt of extension; U_2: not extended.
        return pd.DataFrame(
            {
                "utr_name": ["U", "U", "U", "U_2", "U"],
                "gene_name": "g",
                "utr_size": [10, 500, 650, 5, 501],
                "start": [1000, 1000, 1000, 3000, 1000],
                "end": [1599, 1599, 1599, 3099, 1599],
                "extension": [100, 100, 100, 0, 100],
            }
        )

    def test_sites_longer_than_the_annotated_utr(self):
        var = utr_extension.mark_sites(self._var())
        self.assertListEqual(var.in_extension.tolist(), [False, False, True, False, True])
        plain = self._var().drop(columns="extension")
        self.assertIs(utr_extension.mark_sites(plain), plain)

    def test_sites_in_extensions_are_numbered_last(self):
        names = anndata_processing.site_names(self._var())
        self.assertListEqual(list(names), ["g_1-10", "g_2-500", "g_5-650", "g_3-5", "g_4-501"])
        plain = anndata_processing.site_names(self._var().drop(columns="extension"))
        self.assertListEqual(list(plain), ["g_1-10", "g_2-500", "g_4-650", "g_5-5", "g_3-501"])


def _raw_sizes():
    """Raw sizes of a UTR extended by 100 nt (500 annotated) and of one not extended.

    Their in_extension column is wrong on purpose, as a peak's would be if it
    came from its UTR's first size.
    """
    var = pd.DataFrame(
        {
            "utr_name": ["U", "U", "U", "U", "V"],
            "gene_name": ["g", "g", "g", "g", "h"],
            "utr_size": [100, 101, 560, 561, 40],
            "chrom": "1",
            "start": [1000, 1000, 1000, 1000, 5000],
            "end": [1599, 1599, 1599, 1599, 5099],
            "strand": "+",
            "extension": [100, 100, 100, 100, 0],
            "in_extension": False,
        },
        index=["g_1-100", "g_2-101", "g_3-560", "g_4-561", "h_1-40"],
    )
    counts = np.array([[3, 2, 4, 1, 5], [1, 0, 2, 2, 1]], dtype=np.int32)
    obs = pd.DataFrame(index=["s1", "s2"])
    return ad.AnnData(X=scipy.sparse.csr_matrix(counts), obs=obs, var=var)


class TestSitesOfExtendedMatrices(unittest.TestCase):
    """The commands that make sites anew mark the ones in extensions, and number them last."""

    def _check(self, var, sizes):
        self.assertListEqual(var.utr_size.tolist(), sizes)
        self.assertListEqual(
            var.in_extension.tolist(), [size > 500 for size in sizes[:-1]] + [False]
        )

    def test_call_peaks(self):
        for call in (
            lambda adata: peak_calling_anndata.peak_call_anndata(adata, "kde", bandwidth=3),
            lambda adata: peak_calling_anndata.peak_call_anndata_parallel(
                adata, "kde", bandwidth=3, n_jobs=1
            ),
        ):
            peaks = call(_raw_sizes())
            self._check(peaks.var, [100, 560, 40])
            self.assertListEqual(list(peaks.var_names), ["g_1-100", "g_2-560", "h_1-40"])
            np.testing.assert_array_equal(peaks.X.toarray(), [[5, 5, 5], [1, 4, 1]])

    def test_concatenate(self):
        first, second = _raw_sizes(), _raw_sizes()
        second.obs_names = ["s3", "s4"]
        joined = anndata_processing.concatenate_adata([first, second])
        self.assertEqual(joined.shape, (4, 5))
        self._check(joined.var, [100, 101, 560, 561, 40])

    def test_concatenate_matrices_whose_extensions_stopped_apart(self):
        first, second = _raw_sizes(), _raw_sizes()
        second.obs_names = ["s3", "s4"]
        # The second run's extension of U stopped 40 nt earlier; V is not extended there.
        second.var["end"] = np.where(second.var.utr_name == "U", 1559, 5099)
        second.var["extension"] = np.where(second.var.utr_name == "U", 60, 0)
        second = second[:, ["g_1-100", "g_3-560", "h_1-40"]].copy()
        plain = _raw_sizes()
        plain.obs_names = ["s5", "s6"]
        plain.var["end"] -= plain.var["extension"]
        plain = plain[:, ["g_1-100", "g_2-101", "h_1-40"]].copy()
        plain.var = plain.var.drop(columns=["extension", "in_extension"])
        joined = anndata_processing.concatenate_adata([first, second, plain])
        self.assertEqual(joined.shape, (6, 5))
        self._check(joined.var, [100, 101, 560, 561, 40])
        u = joined.var[joined.var.utr_name == "U"]
        self.assertEqual(set(zip(u.start, u.end, u.extension, strict=True)), {(1000, 1599, 100)})

    def test_mean_sizes_have_no_sites(self):
        sizes = _raw_sizes()
        sizes.obs.index.name = "sample"
        means = anndata_processing.compute_utr_size_means(sizes)
        self.assertNotIn("in_extension", means.var)
        self.assertIn("extension", means.var)

    def test_peak_table(self):
        table = peak_calling_anndata.peak_table(_raw_sizes(), bandwidth=3, n_jobs=1)
        self.assertListEqual(table.utr_size.tolist(), [100, 560, 40])
        self.assertListEqual(table.in_extension.tolist(), [False, True, False])
        self.assertListEqual(list(table.index), ["g_1-100", "g_2-560", "h_1-40"])
        plain = _raw_sizes()
        plain.var["end"] -= plain.var["extension"]
        plain = plain[:, ["g_1-100", "g_2-101", "h_1-40"]].copy()
        plain.var = plain.var.drop(columns=["extension", "in_extension"])
        self.assertNotIn("in_extension", peak_calling_anndata.peak_table(plain, 3, 1).columns)


# A 5' UTR on + (1001-1100; 0-based 1000-1099) and its exon, on a 3 kb chromosome.
BULK_5PRIME_GTF = _line("exon", 1001, 1300, "+", "A", "TA1") + _line(
    "five_prime_utr", 1001, 1100, "+", "A", "TA1"
)
FIRST_OF_PROPER_PAIR = 0x1 | 0x2 | 0x40


def _read1(name, start, length=50):
    """Read 1 of a proper pair on the + strand, its 5' end at *start* (0-based)."""
    a = pysam.AlignedSegment()
    a.query_name = name
    a.query_sequence = "A" * length
    a.flag = FIRST_OF_PROPER_PAIR | 0x20
    a.reference_id = 0
    a.reference_start = start
    a.mapping_quality = 255
    a.cigar = [(0, length)]
    a.query_qualities = pysam.qualitystring_to_array("C" * length)
    a.next_reference_id = 0
    a.next_reference_start = start + 200
    a.template_length = 250
    return a


class TestExtendUtrsCommand(unittest.TestCase):
    """`run --extend-utrs`: a 5' end upstream of the annotated 5' end counts only with it."""

    # 5' ends: three molecules inside the UTR (size 50), two 10 nt upstream of
    # its annotated 5' end (size 110), one 300 nt upstream (size 400).
    READS = (
        ("r1_AAAA", 1050),
        ("r2_CCCC", 1050),
        ("r3_GGGG", 1050),
        ("r4_AAAA", 990),
        ("r5_CCCC", 990),
        ("r6_TTTT", 700),
    )

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.gtf = self.tmp / "annotation.gtf"
        self.gtf.write_text(BULK_5PRIME_GTF)
        self.bam = self.tmp / "S1.bam"
        header = {"HD": {"VN": "1.0", "SO": "coordinate"}, "SQ": [{"SN": "1", "LN": 3000}]}
        with pysam.AlignmentFile(str(self.bam), "wb", header=header) as out:
            for name, start in sorted(self.READS, key=lambda read: read[1]):
                out.write(_read1(name, start))
        pysam.index(str(self.bam))
        pd.DataFrame({"sample_id": ["S1"]}).to_csv(self.tmp / "samples.csv", index=False)
        self.cwd = Path.cwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, self.cwd)

    def _main(self, *args):
        from utrcalling import runtime

        argv = ["utrcalling", *map(str, args)]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
            runtime.main()

    def _run(self, out, *options):
        common = ["-a", self.bam, "-A", "samples.csv", "-f", "five_prime_utr", "-p", "bulk_5prime"]
        self._main("run", self.gtf, *common, "-r", "-o", out, "--no-log-file", *options)
        return ad.read_h5ad(out)

    def test_upstream_ends_count_only_with_the_extension(self):
        plain = self._run("plain.h5ad")
        self.assertListEqual(plain.var.utr_size.tolist(), [50])
        self.assertEqual(plain.X.sum(), 3)
        self.assertNotIn("in_extension", plain.var)
        self.assertNotIn("extend_utrs", plain.uns["utrcalling"])
        summary = pd.read_csv("plain_mapping_summary.tsv", sep="\t", index_col="input")
        # The ends 10 nt upstream: the read 300 nt upstream does not reach the UTR.
        self.assertEqual(summary.loc["total", "outside_utr"], 2)
        self.assertNotIn("molecules_after_extension_stop", summary.columns)

        extended = self._run("extended.h5ad", "--extend-utrs", "500")
        self.assertListEqual(extended.var.utr_size.tolist(), [50, 110])
        self.assertListEqual(extended.var.in_extension.tolist(), [False, True])
        self.assertListEqual(list(extended.var_names), ["a_1-50", "a_2-110"])
        self.assertListEqual(np.asarray(extended.X.todense()).ravel().tolist(), [3, 2])
        # The extension stops 10 nt past the annotated 5' end: the next end is 290 nt further.
        self.assertListEqual(extended.var.extension.tolist(), [10, 10])
        self.assertListEqual(extended.var.start.tolist(), [991, 991])
        record = extended.uns["utrcalling"]
        self.assertEqual((record["extend_utrs"], record["extension_gap"]), (500, 20))
        summary = pd.read_csv("extended_mapping_summary.tsv", sep="\t", index_col="input")
        self.assertEqual(summary.loc["total", "outside_utr"], 0)
        self.assertEqual(summary.loc["total", "molecules"], 6)
        self.assertEqual(summary.loc["total", "molecules_after_extension_stop"], 5)

        every = self._run("every.h5ad", "--extend-utrs", "500", "--extension-gap", "none")
        self.assertListEqual(every.var.utr_size.tolist(), [50, 110, 400])
        self.assertListEqual(every.var.extension.tolist(), [500, 500, 500])
        self.assertEqual(every.uns["utrcalling"]["extension_gap"], "none")
        summary = pd.read_csv("every_mapping_summary.tsv", sep="\t", index_col="input")
        self.assertNotIn("molecules_after_extension_stop", summary.columns)

        short = self._run("short.h5ad", "--extend-utrs", "100", "--extension-gap", "none")
        self.assertListEqual(short.var.utr_size.tolist(), [50, 110])

    def test_count_stops_the_extensions_of_stored_mappings(self):
        common = ["-a", self.bam, "-A", "samples.csv", "-f", "five_prime_utr", "-p", "bulk_5prime"]
        self._main("map-reads", self.gtf, *common, "--extend-utrs", "500", "--no-log-file")
        reference = pd.read_parquet("intermediate/utr_reference_regions.parquet")
        self.assertEqual(reference.loc["A", "extension"], 500)
        self._main(
            "count",
            "intermediate/utr_reference_regions.parquet",
            "-c",
            "intermediate/UTR_sizes_counts.parquet",
            "-A",
            "samples.csv",
            "-p",
            "bulk_5prime",
            "-r",
            "-o",
            "counted.h5ad",
            "--no-log-file",
        )
        counted = ad.read_h5ad("counted.h5ad")
        ran = self._run("ran.h5ad", "--extend-utrs", "500")
        pd.testing.assert_frame_equal(counted.var, ran.var)
        np.testing.assert_array_equal(counted.X.toarray(), ran.X.toarray())
        self.assertEqual(counted.uns["utrcalling"]["extension_gap"], 20)

    def test_molecules_past_the_stop_with_reads_in_the_utr_are_kept(self):
        """keep_first: a UMI whose first read lies past the stop still counts, by its reads inside."""
        reads = (
            ("r0_TTTTTTTT", 650),  # size 450: only past the stop
            ("r1_AAAAAAAA", 700),  # size 400, the first of its UMI, past the stop
            ("r2_CCCCCCCC", 990),  # size 110, in the extension
            ("r3_AAAAAAAA", 1050),  # size 50
            ("r4_GGGGGGGG", 1050),
        )
        header = {"HD": {"VN": "1.0", "SO": "coordinate"}, "SQ": [{"SN": "1", "LN": 3000}]}
        with pysam.AlignmentFile(str(self.bam), "wb", header=header) as out:
            for name, start in reads:
                out.write(_read1(name, start))
        pysam.index(str(self.bam))

        def sizes(out, *options):
            common = ["-a", self.bam, "-A", "samples.csv", "-f", "five_prime_utr"]
            common += ["-p", "smart-seq_cap-readname", "-v", "3"]
            self._main("run", self.gtf, *common, "-r", "-o", out, "--no-log-file", *options)
            adata = ad.read_h5ad(out)
            counts = np.asarray(adata.X.sum(axis=0)).ravel()
            return dict(zip(adata.var.utr_size, counts, strict=True))

        self.assertEqual(sizes("plain.h5ad"), {50: 2})
        self.assertEqual(sizes("stopped.h5ad", "--extend-utrs", "500"), {50: 2, 110: 1})
        every = sizes("every.h5ad", "--extend-utrs", "500", "--extension-gap", "none")
        self.assertEqual(every, {50: 1, 110: 1, 400: 1, 450: 1})

    def test_count_checks_the_reference(self):
        common = ["-a", self.bam, "-A", "samples.csv", "-f", "five_prime_utr", "-p", "bulk_5prime"]
        self._main("map-reads", self.gtf, *common, "--extend-utrs", "500", "--no-log-file")
        count = ["count", "intermediate/utr_reference_regions.parquet"]
        count += ["-c", "intermediate/UTR_sizes_counts.parquet", "-A", "samples.csv"]
        # A 3' protocol for a reference extended at the 5' ends.
        from utrcalling import runtime

        stderr = io.StringIO()
        argv = ["utrcalling", *count, "-p", "10x", "-o", "wrong.h5ad", "--no-log-file"]
        with (
            mock.patch.object(sys, "argv", argv),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as stop,
        ):
            runtime.main()
        self.assertEqual(stop.exception.code, 2)
        error = " ".join(stderr.getvalue().replace("│", " ").split())
        self.assertIn("made for reads that mark the UTRs' five prime end", error)
        # A reference whose settings were lost (pandas before 2.1): the default stop.
        reference = pd.read_parquet("intermediate/utr_reference_regions.parquet")
        reference.attrs = {}
        reference.to_parquet("bare.parquet")
        count[1] = "bare.parquet"
        # A modern mapping can detect the missing reference metadata.
        with self.assertRaises(SystemExit):
            self._main(*count, "-p", "bulk_5prime", "-r", "-o", "unsafe.h5ad", "--no-log-file")
        # In a legacy pair, both tables lack metadata.
        legacy = pd.read_parquet(count[3])
        legacy.attrs = {}
        legacy.to_parquet(count[3])
        with self.assertLogs("utrcalling", "WARNING") as logs:
            self._main(*count, "-p", "bulk_5prime", "-r", "-o", "bare.h5ad", "--no-log-file")
        self.assertIn("settings were lost", "\n".join(logs.output))
        self.assertListEqual(ad.read_h5ad("bare.h5ad").var.extension.tolist(), [10, 10])

    def test_gene_level(self):
        genes = self._run("genes.h5ad", "--extend-utrs", "500", "-s", "gene")
        self.assertListEqual(genes.var.utr_size.tolist(), [50, 110])
        self.assertEqual(genes.X.sum(), 5)
        self.assertNotIn("in_extension", genes.var)  # gene-level sizes join a gene's UTRs

    def test_noncoding_genes(self):
        # A lncRNA L on + whose first exon (2001-2100) holds the 5' ends at 2050.
        self.gtf.write_text(
            BULK_5PRIME_GTF
            + _noncoding_line(2001, 2100, "+", "L", "TL1", "lncRNA")
            + _noncoding_line(2501, 2600, "+", "L", "TL1", "lncRNA")
        )
        bam = pysam.AlignmentFile(str(self.bam))
        reads = [read for read in bam]
        bam.close()
        header = {"HD": {"VN": "1.0", "SO": "coordinate"}, "SQ": [{"SN": "1", "LN": 3000}]}
        with pysam.AlignmentFile(str(self.bam), "wb", header=header) as out:
            for read in [*reads, _read1("r7_AAAA", 2050), _read1("r8_CCCC", 2050)]:
                out.write(read)
        pysam.index(str(self.bam))
        plain = self._run("coding.h5ad")
        self.assertListEqual(plain.var.utr_name.tolist(), ["A"])
        both = self._run("both.h5ad", "--include-noncoding")
        self.assertListEqual(both.var.utr_name.tolist(), ["A", "L"])
        self.assertListEqual(both.var.noncoding.tolist(), [False, True])
        self.assertListEqual(both.var.utr_size.tolist(), [50, 50])  # from the exon's 3' end
        self.assertListEqual(list(both.uns["utrcalling"]["noncoding_biotypes"]), ["lncRNA"])
        others = self._run("others.h5ad", "--include-noncoding", "--noncoding-biotypes", "snoRNA")
        self.assertListEqual(others.var.utr_name.tolist(), ["A"])

    def test_option_values(self):
        from utrcalling import runtime

        tokens = ["run", str(self.gtf), "-a", str(self.bam), "-A", "samples.csv"]
        for options, expected in [
            (["--extend-utrs", "200", "--extension-gap", "NONE"], (200, "none")),
            (["--extend-utrs", "0", "--extension-gap", "5"], (0, 5)),
        ]:
            _, bound, _ = runtime.app.parse_args([*tokens, *options], exit_on_error=False)
            self.assertEqual(
                (bound.arguments["extend_utrs"], bound.arguments["extension_gap"]), expected
            )
        for options, message in [
            (["--extend-utrs", "-5"], "number of nt (0 or more)"),
            (["--extend-utrs", "lots"], "number of nt (0 or more)"),
            (["--extend-utrs", "9", "--extension-gap", "0"], "(1 or more) or none"),
        ]:
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(Exception, re.escape(message)),
            ):
                runtime.app.parse_args([*tokens, *options], exit_on_error=False, print_error=False)

    def _refusal(self, *options):
        from utrcalling import runtime

        argv = ["utrcalling", "run", str(self.gtf), "-a", str(self.bam), "-A", "samples.csv"]
        argv += ["-p", "bulk_5prime", "--no-log-file", *options]
        stderr = io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as stop,
        ):
            runtime.main()
        self.assertEqual(stop.exception.code, 2)
        error = " ".join(stderr.getvalue().replace("│", " ").split())
        self.assertNotIn("Traceback", error)
        return error

    def test_biotypes_without_noncoding_genes_are_refused(self):
        error = self._refusal("--noncoding-biotypes", "lncRNA")
        self.assertIn("--noncoding-biotypes needs --include-noncoding", error)

    def test_a_gap_without_an_extension_is_refused(self):
        error = self._refusal("--extension-gap", "10")
        self.assertIn("--extension-gap needs --extend-utrs: no UTR is extended.", error)


class TestThreePrimeEnds(unittest.TestCase):
    """The read loop counts a read 1 nt past a 3' end: an extension leaves that nt to no gene."""

    def test_a_read_at_the_next_gene_is_not_counted(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        cwd = Path.cwd()
        os.chdir(tmp)
        self.addCleanup(os.chdir, cwd)
        # A (+, 3'UTR 1001-1100), and the exon of another gene C from 1201.
        Path("annotation.gtf").write_text(
            _line("exon", 901, 1100, "+", "A", "TA1")
            + _line("three_prime_utr", 1001, 1100, "+", "A", "TA1")
            + _line("exon", 1201, 1300, "+", "C", "TC1")
        )
        header = {"HD": {"VN": "1.0", "SO": "coordinate"}, "SQ": [{"SN": "1", "LN": 3000}]}
        with pysam.AlignmentFile("S1.bam", "wb", header=header) as out:
            # Reads whose last base is the 1-based 1200 (before C) and 1201 (C's first).
            for name, last in (("in_gap", 1199), ("in_c", 1200)):
                a = _read1(name, last - 29, length=30)
                a.flag = 0  # an unpaired read on +
                a.next_reference_id = -1
                a.next_reference_start = -1
                a.template_length = 0
                out.write(a)
        pysam.index("S1.bam")
        pd.DataFrame({"sample_id": ["S1"]}).to_csv("samples.csv", index=False)
        from utrcalling import runtime

        argv = ["utrcalling", "run", "annotation.gtf", "-a", "S1.bam", "-A", "samples.csv"]
        argv += ["-p", "standard_smartseq", "-r", "-o", "a.h5ad", "--no-log-file"]
        argv += ["--extend-utrs", "500", "--extension-gap", "none"]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
            runtime.main()
        sites = ad.read_h5ad("a.h5ad")
        # A stops at the last base before C, genome position 1200.
        self.assertListEqual(sites.var.end.tolist(), [1200])
        self.assertListEqual(sites.var.utr_size.tolist(), [199])  # the read before C only
        self.assertEqual(sites.X.sum(), 1)


class TestClampingProtocols(unittest.TestCase):
    """bulk_pe places fragments that run past the UTR at its end: at the extended end."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.cwd = Path.cwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, self.cwd)
        # A 3' UTR on + (1001-1100), and pairs whose fragments end at 1060
        # (inside) and at 1300, 200 nt past the UTR.
        Path("annotation.gtf").write_text(
            _line("exon", 901, 1100, "+", "H", "TH1")
            + _line("three_prime_utr", 1001, 1100, "+", "H", "TH1")
        )
        header = {"HD": {"VN": "1.0", "SO": "coordinate"}, "SQ": [{"SN": "1", "LN": 3000}]}
        with pysam.AlignmentFile("S1.bam", "wb", header=header) as out:
            for index, fragment_end in enumerate([1060, 1300, 1300]):
                out.write(self._read(f"p{index}", 1020 + index, fragment_end))
        pysam.index("S1.bam")
        pd.DataFrame({"sample_id": ["S1"]}).to_csv("samples.csv", index=False)

    @staticmethod
    def _read(name, start, fragment_end):
        """Read 1 (+), of a proper pair whose fragment ends at *fragment_end* (0-based)."""
        a = pysam.AlignedSegment()
        a.query_name = name
        a.query_sequence = "A" * 30
        a.flag = FIRST_OF_PROPER_PAIR | 0x20
        a.reference_id = 0
        a.reference_start = start
        a.mapping_quality = 255
        a.cigar = [(0, 30)]
        a.query_qualities = pysam.qualitystring_to_array("C" * 30)
        a.next_reference_id = 0
        a.next_reference_start = fragment_end - 29
        a.template_length = fragment_end - start + 1
        return a

    def _sizes(self, out, *options):
        from utrcalling import runtime

        argv = ["utrcalling", "run", "annotation.gtf", "-a", "S1.bam", "-A", "samples.csv"]
        argv += ["-p", "bulk_pe", "-r", "-o", out, "--no-log-file", *options]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
            runtime.main()
        adata = ad.read_h5ad(out)
        return dict(zip(adata.var.utr_size, np.asarray(adata.X.sum(axis=0)).ravel(), strict=True))

    def test_fragments_past_the_utr_are_placed_at_its_end(self):
        self.assertEqual(self._sizes("plain.h5ad"), {60: 1, 99: 2})
        # At the extended end, 100 nt past the annotated one.
        every = ("--extend-utrs", "100", "--extension-gap", "none")
        self.assertEqual(self._sizes("every.h5ad", *every), {60: 1, 199: 2})
        # The ends stop at the annotated end: the fragments are placed there again.
        self.assertEqual(self._sizes("stopped.h5ad", "--extend-utrs", "100"), {60: 1, 99: 2})


if __name__ == "__main__":
    unittest.main()
