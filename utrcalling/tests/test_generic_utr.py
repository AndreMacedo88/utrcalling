"""Verify end classification independently of GTF ordering and transcript strand."""

import contextlib
import gzip
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from utrcalling import runtime
from utrcalling.core import core, generic_utr, utr_reference
from utrcalling.tests.test_biological_contracts import (
    G3,
    G5,
    aln,
    bam,
    cli,
    line,
    pair,
    region,
    run,
)


def _coding(strand="+", tx="T"):
    lo, hi, start, stop = (902, 997, 902, 998) if strand == "+" else (901, 996, 994, 898)
    return (
        line("CDS", lo, hi, strand, tx=tx)
        + line("start_codon", start, start + 2, strand, tx=tx)
        + line("stop_codon", stop, stop + 2, strand, tx=tx)
    )


class TestGenericUTR(unittest.TestCase):
    def setUp(self):
        work = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(work))

    def _classified(self, contents, end="three_prime"):
        Path("ref.gtf").write_text(contents)
        return generic_utr.classify("ref.gtf", end)

    def test_strands_and_ends_match_explicit_features_in_compressed_gtf(self):
        # A stop may be included in the generic UTR on either strand.
        for strand in ("+", "-"):
            low, high = (901, 998) if strand == "+" else (900, 997)
            generic = (
                line("UTR", 800, low, strand) + line("UTR", high, 1100, strand) + _coding(strand)
            )
            expected = (
                line(G5, 800, 901) + line(G3, 1001, 1100)
                if strand == "+"
                else line(G5, 997, 1100, "-") + line(G3, 800, 897, "-")
            )
            Path("explicit.gtf").write_text(expected)
            with gzip.open("ref.gtf.gz", "wt") as f:
                f.write("##format gtf\n" + generic)
            for feature in (G3, G5):
                want = core.prepare_utr_reference_regions("explicit.gtf", feature)
                got = core.prepare_utr_reference_regions(
                    "ref.gtf.gz", "UTR", generic_utr_end=feature.removesuffix("_utr")
                )
                pd.testing.assert_frame_equal(got, want)
                self.assertEqual(got.attrs["utr_reference"]["classified_utr_rows"], 1)

    def test_missing_opposite_codon_does_not_discard_a_complete_end(self):
        complete = line("transcript", 800, 1100) + _coding() + line("UTR", 1001, 1100)
        # The second transcript has only a 5' UTR, with an incomplete
        # coding end. Its 5' annotation is not a lost 3' feature.
        other = (
            line("transcript", 800, 997, tx="Z")
            + line("CDS", 902, 997, tx="Z")
            + line("start_codon", 902, 904, tx="Z")
            + line("UTR", 800, 901, tx="Z")
        )
        for end, tx in (("five_prime", "Z"), ("three_prime", "T")):
            data, settings = self._classified(complete + other, end)
            self.assertEqual(data.transcript_id.tolist(), [tx])
            self.assertEqual(settings["skipped_gtf_records"], 0)

    def test_isoform_specific_boundaries_never_cross_transcripts(self):
        # Region 1001..1100 is 3' for T, 5' for Z. Gene-wide CDS limits lose both.
        text = (
            line("UTR", 1001, 1100)
            + _coding()
            + line("UTR", 1001, 1100, tx="Z")
            + line("CDS", 1201, 1299, tx="Z")
            + line("start_codon", 1201, 1203, tx="Z")
            + line("stop_codon", 1300, 1302, tx="Z")
        )
        for end, tx in (("five_prime", "Z"), ("three_prime", "T")):
            data, settings = self._classified(text, end)
            self.assertEqual(data.transcript_id.tolist(), [tx])
            self.assertEqual(settings["skipped_gtf_records"], 0)

    def test_split_stop_codon_and_stop_included_in_cds(self):
        text = (
            line("CDS", 901, 996)
            + line("stop_codon", 997, 997)
            + line("stop_codon", 2001, 2002)
            + line("UTR", 997, 997)
            + line("UTR", 2001, 2050)
            + line("UTR", 3001, 3030)
        )
        data, _ = self._classified(text)
        self.assertEqual(data[["start", "end"]].values.tolist(), [[2003, 2050], [3001, 3030]])
        data, _ = self._classified(
            line("CDS", 901, 999) + line("stop_codon", 997, 999) + line("UTR", 997, 1040)
        )
        self.assertEqual(data.start.tolist(), [1000])

    def test_split_start_codon(self):
        text = (
            line("CDS", 901, 901)
            + line("CDS", 2001, 2098)
            + line("start_codon", 901, 901)
            + line("start_codon", 2001, 2002)
            + line("UTR", 800, 900)
        )
        data, _ = self._classified(text, "five_prime")
        self.assertEqual(data.end.tolist(), [900])

    def test_missing_and_conflicting_models_are_reported(self):
        good = (_coding() + line("utr", 1001, 1100)).replace('gene_name "G";', "")
        partial = (
            line("transcript", 801, 1100, tx="P").rstrip()
            + ' tag "basic"; tag "cds_end_NF";\n'
            + _coding(tx="P")
            + line("UTR", 1001, 1100, tx="P")
        )
        bad = (
            line("UTR", 810, 1100)
            + line("UTR", 1001, 1100, strand=".")
            + line("UTR", 1001, 1100, tx="orphan")
            + line("UTR", 1001, 1100, tx="")
            + line("UTR", 1001, 1100, gene="H")
            + _coding(tx="empty")
        )
        with self.assertLogs("utrcalling", level="WARNING") as logs:
            data, settings = self._classified(good + partial + bad)
        self.assertEqual(data.gene_name.tolist(), ["G"])
        self.assertEqual(settings["skipped_gtf_records"], 6)
        self.assertIn("with no clear end of the coding sequence", logs.output[0])

    def test_uncertain_ends_do_not_create_output(self):
        for untrusted in [
            line("CDS", 901, 997),
            _coding().replace('gene_id "G";', 'gene_id "G"; tag "bicistronic";'),
            line("CDS", 901, 997) + line("stop_codon", 905, 907),
            line("CDS", 901, 997) + line("stop_codon", 998, 999) + line("stop_codon", 999, 999),
            line("CDS", 901, 997) + line("stop_codon", 998, 999),
        ]:
            with self.assertRaisesRegex(ValueError, "complete stop codon"):
                self._classified(untrusted + line("UTR", 1001, 1100))
        with self.assertRaisesRegex(
            ValueError, "has a UTR row of transcript T at 1:400-300: GTF rows need"
        ):
            self._classified(line("UTR", 400, 300))
        with self.assertRaisesRegex(ValueError, "Generic UTR rows require"):
            core.prepare_utr_reference_regions("ref.gtf", "UTR")

    def test_why_no_row_could_be_classified(self):
        """The message says why the rows were left out, or that all are of the other end."""
        with self.assertRaises(ValueError) as refusal:
            self._classified(line("UTR", 800, 901) + _coding())
        self.assertEqual(
            str(refusal.exception),
            "No generic UTR row of ref.gtf (1 in all) could be told to be a 3' UTR (all are "
            "on the 5' side of their coding sequences). That needs each transcript's CDS rows "
            "and complete stop codon, with gene_id, transcript_id and a strand: give a GTF "
            "that has them, as GENCODE's do, or three_prime_utr rows.",
        )
        with self.assertRaisesRegex(
            ValueError,
            r"could be told to be a 5' UTR \(rows left out: 1 with no strand, gene_id or "
            r"transcript_id\)",
        ):
            self._classified(line("UTR", 1001, 1100, strand="."), "five_prime")

    def test_coordinates_that_are_not_numbers(self):
        with self.assertRaisesRegex(
            ValueError, r"ref.gtf has a CDS row of transcript T at 1:9O2-997: GTF rows need"
        ):
            self._classified(
                line("CDS", 902, 997).replace("\t902\t", "\t9O2\t") + line("UTR", 1, 9)
            )

    def test_generic_auto_map_and_recount_with_extensions(self):
        gtf = (
            line("exon", 800, 1100)
            + line("UTR", 998, 1100)
            + _coding()
            + line("UTR", 800, 901)
            + line("exon", 1501, 1600, gene="N", tx="N1", kind="lncRNA")
        )
        bam([aln("inside", 1040), aln("extended", 1078), aln("other", 820), aln("nc", 1540)])
        data = run(gtf, options="-i --extend-utrs 40 --include-noncoding")
        replay = cli(
            "count intermediate/utr_reference_regions.parquet -p truseq -A a.csv "
            "-c intermediate/UTR_sizes_counts.parquet"
        )
        for result in (data, replay):
            self.assertEqual(result.X.sum(), 3)
            self.assertEqual(sorted(result.var.utr_size), [68, 68, 106])
            self.assertEqual(result.var.in_extension.sum(), 1)
            self.assertEqual(result.uns["utrcalling"]["utr_feature"], "UTR")
            self.assertEqual(result.uns["utrcalling"]["utr_end"], "three_prime")

    def test_explicit_feature_precedence_and_forced_generic_selection(self):
        gtf = region(1501, 1600) + _coding() + line("UTR", 1001, 1100)
        bam([aln("generic", 1040), aln("explicit", 1550)])
        self.assertEqual(run(gtf).var.utr_size.tolist(), [78])
        self.assertEqual(run(gtf, options="-f UTR").var.utr_size.tolist(), [68])

    def _refusal(self, gtf, mode="truseq", options=""):
        """Run `run` on *gtf*: its exit code and its error, on one line."""
        bam(pair("a", 1040, 1090) if mode == "bulk_5prime" else [aln("a", 1040)])
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as stop:
            run(gtf, mode, options)
        return stop.exception.code, " ".join(stderr.getvalue().replace("│", " ").split())

    def test_explicit_end_feature_on_a_gencode_gtf_names_the_generic_feature(self):
        """GENCODE marks both ends as UTR: -f three_prime_utr finds nothing, and says why."""
        for mode, feature, end, codon in [
            ("truseq", G3, "3'", "stop"),
            ("bulk_5prime", G5, "5'", "start"),
        ]:
            with self.subTest(feature=feature):
                code, error = self._refusal(
                    _coding() + line("UTR", 801, 901) + line("UTR", 998, 1100),
                    mode,
                    f"-f {feature}",
                )
                self.assertEqual(code, 2)
                self.assertIn(
                    f"genes.gtf has no {feature} rows: like GENCODE and Cell Ranger GTFs, it "
                    "marks the UTRs of both ends as UTR. Leave out -f/--feature, or use -f UTR: "
                    f"utrcalling then takes the {end} UTRs from these rows, by each "
                    f"transcript's CDS and {codon} codon.",
                    error,
                )
                self.assertNotIn("Traceback", error)

    def test_generic_feature_on_an_ensembl_gtf_names_the_explicit_feature(self):
        code, error = self._refusal(region(), options="-f UTR")
        self.assertEqual(code, 2)
        self.assertIn(
            "genes.gtf has no generic UTR rows to classify, but it has three_prime_utr rows "
            "(Ensembl style). Leave out -f/--feature, or use -f three_prime_utr.",
            error,
        )

    def test_gtf_without_utrs_lists_its_feature_types(self):
        """Without -f, both the explicit and the generic rows were looked for."""
        code, error = self._refusal(line("exon", 1001, 1100) + _coding())
        self.assertEqual(code, 2)
        self.assertIn(
            "genes.gtf has no three_prime_utr or generic UTR rows. Its feature types "
            "(column 3) are: CDS, exon, start_codon, stop_codon. Check -f/--feature, and that "
            "this is the GTF you meant.",
            error,
        )

    def test_gtf_without_utr_rows_classifies_to_an_empty_table(self):
        """The caller, which knows the feature asked for, explains it."""
        data, settings = self._classified(line("exon", 1001, 1100) + _coding())
        self.assertTrue(data.empty)
        self.assertEqual(settings, {})
        with self.assertRaisesRegex(utr_reference.MissingFeatureError, "no UTR rows"):
            core.prepare_utr_reference_regions("ref.gtf", "UTR", generic_utr_end="three_prime")

    def test_five_prime_map_reads_uses_protocol_end(self):
        bam(pair("f_ACGTACGT", 840, 890) + pair("r_ACGTACGT", 1040, 1090))
        gtf = _coding() + line("UTR", 801, 901) + line("UTR", 998, 1100)
        data = run(gtf, "bulk_5prime", "-f UTR")
        self.assertEqual(data.X.sum(), 1)
        self.assertEqual(data.var.utr_size.tolist(), [62])
        self.assertEqual(data.uns["utrcalling"]["utr_end"], "five_prime")
        # The standalone mapper must make the same selection automatically.
        args = "utrcalling map-reads genes.gtf -a S1.bam -A a.csv -p bulk_5prime --cores 1 --no-log-file"
        with patch.object(sys, "argv", args.split()):
            runtime.main()
        stored = cli(
            "count intermediate/utr_reference_regions.parquet -p bulk_5prime -A a.csv "
            "-c intermediate/UTR_sizes_counts.parquet"
        )
        self.assertEqual(stored.X.sum(), 1)
        self.assertEqual(stored.var.utr_size.tolist(), [62])
        self.assertEqual(stored.uns["utrcalling"]["utr_feature"], "UTR")
