"""Independent genomic coordinates, library identities and molecule-level controls."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pysam
from scipy import sparse

from utrcalling import runtime
from utrcalling.core import anndata_processing as ap
from utrcalling.core import barcode_filtering, core, genome, utr_mapping, utr_reference
from utrcalling.core import peak_calling_anndata as pc
from utrcalling.core.peak_calling.scores import share_at_frequent_sites
from utrcalling.core.stats import design

CB = "AAACCCAAGAAACACT"
U = "AACGATTTCCGA"
G3 = "three_prime_utr"
G5 = "five_prime_utr"
EXT = "--extend-utrs 100"


def line(
    feature: str,
    lo: int,
    hi: int,
    strand: str = "+",
    gene: str = "G",
    tx: str = "T",
    kind: str = "protein_coding",
) -> str:
    attr = (
        f'gene_id "{gene}"; transcript_id "{tx}"; gene_name "{gene}"; transcript_biotype "{kind}";'
    )
    return f"1\tref\t{feature}\t{lo}\t{hi}\t.\t{strand}\t.\t{attr}\n"


def region(
    lo: int = 1001, hi: int = 1100, strand: str = "+", gene: str = "G", tx: str = "T", f: str = G3
) -> str:
    return line("exon", lo, hi, strand, gene, tx) + line(f, lo, hi, strand, gene, tx)


def aln(
    name: str,
    start: int,
    flag: int = 16,
    n: int = 30,
    mate: int | None = None,
    tlen: int = 0,
    cb: str | None = None,
    ub: str = U,
    cigar: str | None = None,
) -> pysam.AlignedSegment:
    a = pysam.AlignedSegment()
    a.query_name, a.query_sequence, a.flag = name, "A" * n, flag
    a.reference_id, a.reference_start, a.mapping_quality = 0, start - 1, 60
    a.cigarstring = cigar or f"{n}M"
    if mate is not None:
        a.next_reference_id, a.next_reference_start, a.template_length = 0, mate - 1, tlen
    if cb is not None:
        a.tags = [("CB", cb), ("UB", ub)]
    return a


def pair(
    name: str, lo: int, hi: int, reverse: bool = False, n: int = 30
) -> list[pysam.AlignedSegment]:
    # 1-based inclusive fragment coordinates
    right = hi - n + 1
    return [
        aln(name, lo, 163 if reverse else 99, n, right, hi - lo + 1),
        aln(name, right, 83 if reverse else 147, n, lo, lo - hi - 1),
    ]


def bam(records: list[pysam.AlignedSegment], sample: str = "S1", chrom: str = "1") -> None:
    path = sample + ".bam"
    header = {"HD": {"SO": "coordinate"}, "SQ": [{"SN": chrom, "LN": 5000}]}
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        for record in sorted(records, key=lambda a: a.reference_start):
            out.write(record)
    pysam.index(path)


def cli(args: str) -> ad.AnnData:
    with patch.object(
        sys,
        "argv",
        ["utrcalling", *args.split(), "--cores", "1", "--no-log-file", "-r", "-o", "result.h5ad"],
    ):
        runtime.main()
    return ad.read_h5ad("result.h5ad")


@contextlib.contextmanager
def refused(test: unittest.TestCase, pattern: str):
    """The command stops with a clean error, exit status 2, whose message matches *pattern*."""
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), test.assertRaises(SystemExit) as stopped:
        yield
    test.assertEqual(stopped.exception.code, 2)
    message = " ".join(stderr.getvalue().replace("│", " ").split())
    test.assertRegex(message, pattern)
    test.assertNotIn("Traceback", message)


def run(
    gtf: str,
    mode: str = "truseq",
    options: str = "",
    inputs: str = "S1.bam",
    csv: str = "sample_id,treatment\nS1,control\n",
) -> ad.AnnData:
    Path("genes.gtf").write_text(gtf)
    Path("a.csv").write_text(csv)
    return cli(f"run genes.gtf -a {inputs} -A a.csv -p {mode} {options}")


class MappingContracts(unittest.TestCase):
    def setUp(self):
        work = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(work))

    def test_smartseq_sample_restriction(self) -> None:
        """A missing library cannot gain a molecule by error correction in its batch."""
        # Reverse R1 with a 6 nt sample barcode and the same 8 nt UMI in each case.
        sheet = "sample_id,barcode,batch\nS1,AAACCC,1\nS2,GGTACC,1\n"

        def assigned(barcode: str) -> tuple[list[str], int]:
            mates = pair("read", 1011, 1090, reverse=True)
            tag = (barcode + "AACGTTGA").translate(str.maketrans("ACGT", "TGCA"))[::-1]
            mates[1].query_sequence = "A" * 30 + tag
            mates[1].cigarstring = "30M14S"
            bam(mates)
            data = run(region(), "smartseq", "-L True", csv=sheet)
            return data.obs.sample_id.to_list(), int(data.X.sum())

        self.assertEqual(assigned("AAACCC"), (["S1"], 1))
        self.assertEqual(assigned("AAACCA"), (["S1"], 1))
        # Neither an exact hit on S2 nor a one-base rescue to S2 belongs in S1.
        self.assertEqual([assigned(b) for b in ("GGTACC", "GGTACA")], [([], 0), ([], 0)])

    def test_smartseq_rejects_neighbouring_foreign_barcodes_before_collapse(self):
        def read(barcode):
            mates = pair(barcode, 1011, 1090, reverse=True)
            mates[1].query_sequence = "A" * 30 + utr_mapping._reverse_complement(
                barcode + "AACGTTGA"
            )
            mates[1].cigarstring = "30M14S"
            return mates

        bam(read("AAACCC") + read("AAACCA") + read("AAACCG"))
        sheet = "sample_id,barcode\nS1,AAACCC\nS2,AAACCA\n"
        data = run(region(), "smartseq", "-i", csv=sheet)
        self.assertEqual(data.obs.sample_id.to_list(), ["S1"])
        self.assertEqual(data.X.sum(), 1)
        self.assertEqual(
            data.uns["utrcalling"]["mapping_summary"].loc["total", "sample_barcode_mismatch"], 2
        )
        replay = cli(
            "count intermediate/utr_reference_regions.parquet -c intermediate/UTR_sizes_counts.parquet -A a.csv -p smartseq"
        )
        self.assertEqual(replay.obs.sample_id.to_list(), ["S1"])
        self.assertEqual(replay.X.sum(), 1)
        with refused(self, "No sample_id of the annotations file is in the path of S1.bam"):
            run(region(), "smartseq", csv=sheet.replace("S1", "unknown"))
        with refused(self, "The annotations file lists the sample_id S1 more than once: list"):
            run(region(), "smartseq", csv=sheet + "S1,AAACCG\n")

    def test_recount_stops_a_swap_of_sample_ids(self) -> None:
        """An existing matrix must keep the original BAM-to-sample relationship."""
        for idx in [1, 2]:
            bam([aln("tag", 1030 + idx * 10, 0, cb=CB + "-1")], f"S{idx}")
        sheet = f"barcode,batch,sample_id\n{CB},1,S1\n{CB},2,S2\n"
        data = run(region(), "standard_10x", "-i", inputs="S1.bam S2.bam", csv=sheet)
        self.assertEqual(data.obs.sample_id.to_list(), ["S1", "S2"])
        Path("a.csv").write_text(f"barcode,batch,sample_id\n{CB},1,S2\n{CB},2,S1\n")
        with self.assertRaises(SystemExit) as stopped:
            cli(
                "count intermediate/utr_reference_regions.parquet -c intermediate/UTR_sizes_counts_merged_union.parquet -A a.csv -p standard_10x"
            )

        self.assertEqual(stopped.exception.code, 2)

    def test_ambiguous_batch_count_requires_a_mapping(self) -> None:
        """Two unrelated single-well runs cannot both be assigned to one listed batch."""
        for sample in ["S1", "S2"]:
            bam([aln("a", 1040, 0, cb=CB + "-1")], sample)
        with refused(self, "has 1 batch for 2 BAM files: .* give a BAM file per batch"):
            run(region(), "standard_10x", inputs="S1.bam S2.bam", csv=f"barcode,batch\n{CB},1\n")

    def test_recount_allows_reordered_rows_and_changed_covariates(self):
        for i in [1, 2]:
            bam([aln("tag", 1030 + i * 10, 0, cb=CB + "-1")], f"S{i}")
        header = "barcode,batch,sample_id,treatment\n"
        rows = [f"{CB},{i},S{i},old\n" for i in (1, 2)]
        original = run(
            region(), "standard_10x", "-i", inputs="S1.bam S2.bam", csv=header + "".join(rows)
        )
        Path("a.csv").write_text(header + "".join(reversed(rows)).replace("old", "new"))
        args = "count intermediate/utr_reference_regions.parquet -A a.csv -p standard_10x -c "
        replay = cli(args + "intermediate/UTR_sizes_counts_merged_union.parquet")
        self.assertEqual(replay.obs.sample_id.to_list(), ["S1", "S2"])
        self.assertEqual(replay.obs.treatment.to_list(), ["new", "new"])
        np.testing.assert_array_equal(original.X.toarray(), replay.X.toarray())
        frame = pd.read_parquet("intermediate/UTR_sizes_counts_1.parquet")
        frame.attrs.clear()
        frame.to_parquet("legacy.parquet")
        self.assertEqual(cli(args + "legacy.parquet").X.sum(), 1)

    def test_gene_intersection_uses_the_gene_axis(self) -> None:
        """Both inputs have the same valid site in the second UTR block."""
        gtf = region() + region(2001, 2100)
        for sample in ["S1", "S2"]:
            bam([aln("a", 1073, 16, cigar="28M900N2M")], sample)
        for mode in ("union", "intersection"):
            with self.subTest(mode=mode):
                data = run(
                    gtf,
                    "truseq",
                    "-s gene -m " + mode,
                    inputs="S1.bam S2.bam",
                    csv="sample_id\nS1\nS2\n",
                )
                self.assertEqual(data.var.utr_size.to_list(), [101])
                self.assertEqual(data.X.toarray().tolist(), [[1], [1]])

    def test_minus_strand_junction_survives_recount_and_extension_stop(self):
        gtf = region(strand="-") + region(2001, 2100, strand="-")
        for sample in ["S1", "S2"]:
            bam([aln("a", 1099, 0, cigar="2M900N28M")], sample)
        data = run(
            gtf,
            "truseq",
            "-s gene -m intersection -i " + EXT,
            inputs="S1.bam S2.bam",
            csv="sample_id\nS1\nS2\n",
        )
        replay = cli(
            "count intermediate/utr_reference_regions.parquet -c intermediate/UTR_sizes_counts_merged_intersection.parquet -A a.csv -p truseq -s gene -m intersection"
        )
        for result in (data, replay):
            self.assertEqual(result.var.utr_size.to_list(), [101])
            self.assertEqual(result.X.toarray().tolist(), [[1], [1]])

    def test_gene_intersection_requires_eligible_reads_in_the_same_block(self):
        gtf = region() + region(2001, 2100)
        # Both inputs have a first-block read. Only S1 passes the size filter
        # there. S2's extra later-block read must not rescue the first block.
        bam([aln("long", 1030)], "S1")
        bam([aln("short", 1001, cigar="2M28S"), aln("later", 2030)], "S2")
        args = dict(inputs="S1.bam S2.bam", csv="sample_id\nS1\nS2\n")
        self.assertEqual(run(gtf, options="-s gene -m union", **args).X.sum(), 2)
        self.assertEqual(run(gtf, options="-s gene -m intersection", **args).X.sum(), 0)

    def test_untyped_utr_requires_end_classification(self) -> None:
        """Spelling out the generic feature must not bypass end validation."""
        bam([aln("a", 1040)])
        with refused(self, "No generic UTR row of genes.gtf .* could be told to be a 3' UTR"):
            run(region(f="UTR"), "truseq", "-f UTR")

    def test_terminal_deletion_is_not_a_read_base(self) -> None:
        """Aligned bases end at 1069, five bases before the end of the CIGAR span."""
        bam([aln("a", 1040, cigar="30M5D")])
        data = run(region())
        self.assertEqual(data.var.utr_size.to_list(), [68])

    def test_leading_gap_on_minus_strand_and_gapped_alignment(self):
        for cigar in ["5D30M", "3S5N27M", "5D15M5D15M"]:
            with self.subTest(cigar=cigar):
                bam([aln("a", 1040, flag=0, cigar=cigar)])
                site = run(region(strand="-"))
                self.assertEqual(site.var.utr_size.to_list(), [55])
        # A terminal reference gap cannot support a site past the annotation.
        bam([aln("b", 1071, cigar="30M5N")])
        site = run(region(), options=EXT)
        self.assertEqual(site.var.utr_size.to_list(), [99])
        self.assertEqual(site.var.extension.to_list(), [0])

    def test_generic_utr_also_rejected_for_five_prime(self):
        bam(pair("a", 1040, 1090))
        with refused(self, "No generic UTR row of genes.gtf .* could be told to be a 5' UTR"):
            run(region(f="utr"), "bulk_5prime", "-f utr")

    def test_exact_distal_boundary_on_both_strands(self):
        for strand in ("+", "-"):

            def reads(excess, strand=strand):
                if strand == "+":
                    return aln(str(excess), 1071 + excess, 16)
                return aln(str(excess), 1001 - excess, 0)

            bam([reads(0), reads(1)])
            plain = run(region(strand=strand))
            self.assertEqual(plain.var.utr_size.tolist(), [99])
            extended = run(region(strand=strand), options=EXT)
            self.assertEqual(extended.var.utr_size.tolist(), [99, 100])
            self.assertEqual(extended.var.in_extension.tolist(), [False, True])
            self.assertEqual(extended.var.extension.tolist(), [1, 1])
            self.assertEqual(
                genome.site_positions(extended.var, "three_prime").tolist(),
                [1100, 1101] if strand == "+" else [1001, 1000],
            )
            bam([reads(0), reads(21)])
            stopped = run(region(strand=strand), options=EXT)
            self.assertEqual(stopped.var.utr_size.tolist(), [99])
            self.assertEqual(stopped.var.extension.tolist(), [0])

    def test_split_pair_uses_distal_block_in_transcript_order(self):
        for strand, lo, hi, block in (("+", 1061, 2030, "G_2"), ("-", 1071, 2040, "G")):
            bam(pair("f", lo, hi, reverse=strand == "+"))
            # The distal end is at local size 29, smaller than the other mate.
            gtf = region(2001, 2100, strand) + region(strand=strand)
            for platform in ("truseq", "bulk_pe"):
                with self.subTest(strand=strand, platform=platform):
                    local = run(gtf, platform, "-s utr")
                    self.assertEqual(local.var.utr_name.tolist(), [block])
                    self.assertEqual(local.var.utr_size.tolist(), [29])
                    self.assertEqual(local.X.sum(), 1)
                    gene = run(gtf, platform, "-s gene -i")
                    self.assertEqual(gene.var.utr_size.tolist(), [129])
                    self.assertEqual(gene.X.sum(), 1)
                    summary = gene.uns["utrcalling"]["mapping_summary"].loc["total"]
                    self.assertEqual(summary["ambiguous_fragments"], 0)
                    self.assertEqual(summary["molecules"], 1)

    def test_fragment_workers_resolve_splice_and_read_groups(self):
        from utrcalling.core import protocol

        one = pair("same", 1091, 2080, reverse=True)
        one[0].cigarstring = "10M900N20M"
        two = pair("same", 1041, 2070, reverse=True)
        for number, mates in enumerate((one, two)):
            for mate in mates:
                mate.set_tag("RG", str(number))
        bam(one + two)
        Path("ref.gtf").write_text(region() + region(2001, 2100, tx="other"))
        ref = core.prepare_utr_reference_regions("ref.gtf", G3)
        intervals = utr_mapping.generate_utr_intervals(ref.iloc[::-1])
        p = protocol.create(
            "bulk_pe", 3, annotations=pd.DataFrame({"sample_id": ["S1"]}), alignments=["S1.bam"]
        )
        for parallel in (True, False):
            mapped = utr_mapping.map_reads_to_utr(
                "S1.bam", intervals, p, read="any", parallel=parallel, n_jobs=2
            )
            self.assertEqual(sorted(mapped.utr_size), [69, 79])
            self.assertEqual(mapped.utr_name.tolist(), ["G_2", "G_2"])

        # A hand-built reference without a gene column cannot establish
        # identity from the suffixes of its block names.
        unknown = utr_mapping.generate_utr_intervals(ref.drop(columns="name"))
        ambiguous = utr_mapping.map_reads_to_utr("S1.bam", unknown, p, read="any", parallel=False)
        self.assertTrue(ambiguous.empty)
        self.assertEqual(ambiguous.attrs["mapping_summary"]["ambiguous_fragments"], 2)

    def test_same_strand_competing_genes_still_ambiguous(self):
        bam(pair("f", 1021, 2080, reverse=True))
        for gtf in (
            region() + region(2001, 2100, gene="H", tx="B"),
            region() + region(2001, 2100) + region(2020, 2080, gene="H", tx="B"),
        ):
            for platform in ("truseq", "bulk_pe"):
                self.assertEqual(run(gtf, platform, "-s gene").X.sum(), 0)

    def test_split_fragment_falls_back_when_distal_extension_stops(self):
        gtf = region() + region(2001, 2100)
        bam(pair("f", 1021, 2180, reverse=True))
        bam(pair("g", 1021, 1080, reverse=True), "S2")
        for platform, expected in (("truseq", [49, 79]), ("bulk_pe", [79, 99])):
            data = run(
                gtf,
                platform,
                "-i -m intersection " + EXT,
                inputs="S1.bam S2.bam",
                csv="sample_id\nS1\nS2\n",
            )
            replay = cli(
                "count intermediate/utr_reference_regions.parquet "
                "-c intermediate/UTR_sizes_counts_merged_intersection.parquet "
                f"-p {platform} -A a.csv -m intersection"
            )
            for result in (data, replay):
                self.assertEqual(sorted(result.var.utr_size), expected)
                self.assertEqual(result.X.sum(), 2)

    def test_split_pair_without_support_in_either_extension_is_excluded(self):
        # Two alternative transcript ends. Neither mate reaches an annotated base.
        bam(pair("f", 1141, 2180, reverse=True))
        for platform in ("truseq", "bulk_pe"):
            result = run(region() + region(2001, 2100, tx="other"), platform, EXT)
            self.assertEqual(result.X.sum(), 0)

    def test_split_pair_with_supported_extension_stays_distal(self):
        bam(pair("f", 1021, 2115, reverse=True))
        for platform in ("truseq", "bulk_pe"):
            result = run(region() + region(2001, 2100), platform, EXT)
            self.assertEqual(result.var.utr_name.tolist(), ["G_2"])
            self.assertEqual(result.var.utr_size.tolist(), [114])
            self.assertEqual(result.X.sum(), 1)

    def test_fragment_cannot_support_two_facing_genes(self):
        bam(pair("f", 1111, 1190))
        facing = region() + region(1201, 1300, "-", "H", "Z")
        for options in (EXT, EXT + " --extension-gap none"):
            counted = run(facing, "bulk_pe", options)
            self.assertEqual(counted.X.sum(), 0)
            self.assertEqual(
                counted.uns["utrcalling"]["mapping_summary"].loc["total", "ambiguous_fragments"], 1
            )

    def test_clipped_and_skipped_bases_cannot_create_support(self):
        records = [
            aln("spliced", 951, 99, 80, 1201, 280, cigar="40M200N40M"),
            aln("spliced", 1201, 147, 30, 951, -280),
        ]
        bam(records)
        self.assertEqual(run(region(), "bulk_pe").X.sum(), 0)
        bam(pair("far", 1140, 1190) + pair("inside", 1040, 1089))
        sites = run(region(), "bulk_pe", EXT)
        self.assertEqual(sites.var.utr_size.tolist(), [88])
        self.assertEqual(sites.X.sum(), 1)

    def test_stranded_pair_and_primary_records(self):
        bam(
            [
                *pair("f", 1010, 1090, reverse=True),
                aln("supplementary", 1040, 16 + 2048),
                aln("bad", 1040, 16 + 512),
            ]
        )
        sites = run(region() + region(1001, 1100, "-", "H", "Z"))
        self.assertEqual(sites.var.utr_name.tolist(), ["G"])
        self.assertEqual(sites.var.utr_size.tolist(), [89])
        self.assertEqual(sites.X.sum(), 1)
        self.assertEqual(sites.obs["treatment"].tolist(), ["control"])

    def test_recover_an_intermediate_candidate_in_each_direction(self):
        bam([aln(str(i), s, 0, cb=CB + "-1") for i, s in enumerate([1040, 1081, 1140])])
        data = run(region(), "standard_10x", EXT + " -i", csv=f"barcode\n{CB}-1\n")
        self.assertEqual(data.var.utr_size.tolist(), [109])
        self.assertEqual(data.var.extension.tolist(), [10])
        recount = cli(
            "count intermediate/utr_reference_regions.parquet -c intermediate/UTR_sizes_counts.parquet -A a.csv -p standard_10x"
        )
        pd.testing.assert_frame_equal(data.var, recount.var)
        self.assertEqual(recount.X.sum(), 1)
        bam([r for i, s in enumerate([940, 991]) for r in pair(f"r{i}_AACGTTCG", s, s + 89)])
        data = run(region(f=G5), "smart-seq_cap-readname", EXT)
        self.assertEqual(data.var.utr_size.tolist(), [110])

    def test_first_annotated_start_wins_on_minus_strand(self):
        # The first R1 is annotated. A later start of the same molecule
        # cannot lengthen it, or help another molecule bridge a gap.
        bam(
            pair("a_AACGTTCG", 1010, 1090, True)
            + pair("b_AACGTTCG", 1030, 1110, True)
            + pair("c_CCGTAATC", 1050, 1130, True)
        )
        data = run(region(f=G5, strand="-"), "smart-seq_cap-readname", EXT)
        self.assertEqual(data.var.utr_size.tolist(), [90])
        self.assertEqual(data.var.extension.tolist(), [0])
        self.assertEqual(data.X.sum(), 1)

    def test_five_prime_terminal_base_stays_annotated_after_concat(self):
        bam(pair("a_AACGTTCG", 1001, 1080))
        plain = run(region(f=G5), "bulk_5prime")
        bam(pair("b_CCGTAATC", 1991, 2080))
        extended = run(region(2001, 2100, f=G5, gene="H"), "bulk_5prime", EXT)
        extended.obs_names = ["S2"]
        combined = ap.concatenate_adata([plain, extended])
        sites = combined.var.set_index("utr_name")
        self.assertEqual(sites.loc["G", "annotated_max_size"], 100)
        self.assertFalse(sites.loc["G", "in_extension"])
        self.assertTrue(sites.loc["H", "in_extension"])

    def test_excluded_cell_cannot_bridge_a_gap(self):
        bam(
            [
                aln("inside", 1040, 0, cb=CB + "-1"),
                aln("far", 1101, 0, cb=CB + "-1", ub="G" * 12),
                aln("excluded", 1086, 0, cb="C" + CB[1:] + "-1"),
            ]
        )
        data = run(region(), "standard_10x", EXT, csv=f"barcode\n{CB}-1\n")
        self.assertEqual(data.var.utr_size.tolist(), [68])
        self.assertEqual(data.X.sum(), 1)

    def test_corrected_cells_in_separate_libraries(self):
        for sample in ["S1", "S2"]:
            bam([aln("R2", 1040, 0, cb=CB + "-1")], sample)
        both = run(
            region(),
            "standard_10x",
            inputs="S1.bam S2.bam",
            csv=f"barcode,batch\n{CB},1\n{CB},12\n",
        )
        self.assertEqual(both.obs_names.tolist(), [CB + "-1", CB + "-12"])
        np.testing.assert_array_equal(both.X.toarray(), [[1], [1]])

    def test_library_identity_follows_sample_ids_and_local_gem_wells(self):
        for sample, pos in [("S1", 1040), ("S2", 1050)]:
            bam([aln("R2", pos, 0, cb=CB + "-1")], sample)
        csv = f"barcode,batch,sample_id\n{CB}-1,1,S1\n{CB}-1,12,S2\n"
        both = run(region(), "standard_10x", inputs="S2.bam S1.bam", csv=csv)
        self.assertEqual(both.obs_names.tolist(), [CB + "-1", CB + "-12"])
        np.testing.assert_array_equal(both.X.toarray(), np.eye(2))
        with refused(self, "S2.bam matches 0 samples of the annotations file"):
            run(region(), "standard_10x", inputs="S2.bam S1.bam", csv=csv.replace("S2", "S3"))
        other_cell = csv.replace(f"{CB}-1,12,S2", "AAACCCAAGAAACACA-1,1,S2")
        with refused(self, "The BAM files S2.bam, S1.bam share the batch 1 in the annotations"):
            run(region(), "standard_10x", inputs="S2.bam S1.bam", csv=other_cell)
        with refused(self, "The annotations file has 3 samples .* for 2 BAM files: give a BAM"):
            run(region(), "standard_10x", inputs="S2.bam S1.bam", csv=csv + f"{CB}-1,13,S3\n")
        with self.assertRaises(SystemExit):
            run(region(), "standard_10x", csv=csv.replace(",12,", ",1,"))
        bam([aln("a", 1040, 0, cb=CB + "-1"), aln("b", 1050, 0, cb=CB + "-12")])
        aggregated = run(region(), "standard_10x", csv=csv.replace("-1,12", "-12,12"))
        np.testing.assert_array_equal(aggregated.X.toarray(), np.eye(2))
        with refused(self, "has the GEM well suffix of a BAM file that aggregates several"):
            run(region(), "standard_10x", inputs="S1.bam S2.bam", csv=csv)
        single = run(region(), "standard_10x", inputs="S2.bam", csv=f"barcode,batch\n{CB}-1,12\n")
        self.assertEqual(single.obs_names.tolist(), [CB + "-12"])

    def test_intersection_after_stopping(self):
        bam([aln("inside", 1040)])
        bam([aln("isolated", 1140)], "S2")
        args = dict(inputs="S1.bam S2.bam", csv="sample_id,treatment\nS1,A\nS2,B\n")
        data = run(region(), options=EXT + " -m intersection -i", **args)
        self.assertEqual(data.X.sum(), 0)
        self.assertEqual(
            cli(
                "count intermediate/utr_reference_regions.parquet -c intermediate/UTR_sizes_counts_merged_intersection.parquet -A a.csv -p truseq -m intersection"
            ).X.sum(),
            0,
        )

    def test_bad_inputs_do_not_look_like_empty_experiments(self):
        bam([aln("one", 1040)], chrom="chr1")
        with refused(self, "S1.bam shares no chromosome with the UTRs of the GTF: it has chr1"):
            run(region())
        bam([aln("one", 1040)])
        Path("S1.bam.bai").rename("unused.bai")
        with refused(self, "S1.bam has no index"):
            run(region())
        Path("unused.bai").rename("S1.bam.bai")  # the BAM files are checked before the GTF
        with refused(self, "No generic UTR row of genes.gtf"):
            run(region(f="UTR"), options="--include-noncoding")
        with refused(
            self, "--extend-utrs needs the exon rows of the GTF file, .* or leave it out."
        ):
            run(line(G3, 1001, 1100), options=EXT)
        with refused(self, "--extend-utrs and --include-noncoding need the exon rows"):
            run(line(G3, 1001, 1100), options=EXT + " --include-noncoding")
        with refused(
            self,
            "-f three_prime_utr gives 3' UTRs, and ProtocolBulkFivePrime reads mark 5' ends: "
            "leave out -f/--feature, or use -f five_prime_utr.",
        ):
            run(region(), "bulk_5prime", "-f three_prime_utr")
        with self.assertRaises(SystemExit):
            run(region(), inputs="S1_control.bam", csv="sample_id\nS1\ncontrol\n")

    def test_mapping_files_are_disjoint_and_compatible(self):
        bam([aln("one", 1040)])
        bam([aln("two", 1050)], "S2")
        data = run(
            region(), options="-i", inputs="S1.bam S2.bam", csv="sample_id,treatment\nS1,A\nS2,B\n"
        )
        self.assertEqual(data.X.sum(), 2)
        self.assertEqual(data.obs.treatment.tolist(), ["A", "B"])
        with self.assertRaises(SystemExit):
            run(region(), inputs="S1.bam ./S1.bam", csv="sample_id,treatment\nS1,A\nS2,B\n")
        files = sorted(Path("intermediate").glob("UTR_sizes_counts_*.parquet"))
        base = "count intermediate/utr_reference_regions.parquet -p truseq -A a.csv -c "
        self.assertEqual(cli(base + " ".join(map(str, files[:2]))).X.sum(), 2)
        with self.assertRaises(SystemExit):
            cli(base + " ".join(map(str, files)))
        with self.assertRaises(SystemExit):
            cli(base + str(files[-1]) + " -m intersection")
        frame = pd.read_parquet(files[0])
        frame.to_parquet("copied.parquet")
        with self.assertRaises(SystemExit):
            cli(base + str(files[0]) + " copied.parquet")
        frame.attrs["mapping_settings"] = {"dedup_strategy": "different"}
        frame.to_parquet("copied.parquet")
        with self.assertRaises(SystemExit):
            cli(base + str(files[1]) + " copied.parquet")
        with self.assertRaises(SystemExit):
            cli(base.replace("truseq", "bulk_pe") + str(files[1]))

    def test_gene_axis_starts_at_coding_boundary(self):
        gtf = (
            region(f=G5)
            + line("exon", 2001, 2200, "+", "G", "T")
            + line(G5, 2001, 2100)
            + line("exon", 2001, 2200, "+", "G", "T2")
            + line(G5, 2001, 2100, "+", "G", "T2")
        )
        bam(pair("f_AACGTTCA", 991, 1090) + pair("g_ATCATTCC", 2001, 2090))
        data = run(gtf, "bulk_5prime", "-s gene " + EXT)
        self.assertEqual(data.var.utr_size.tolist(), [100, 210])
        bam([aln("lnc", 1550)])
        data = run(
            region() + line("exon", 1500, 1700, "+", "L", "Q", "lncRNA"),
            options="--include-noncoding -s gene",
        )
        self.assertEqual(data.var.noncoding.tolist(), [True])

    def test_raw_barcode_rescue_before_deduplication(self):
        changed = "C" + CB[1:]
        records = []
        for i, barcode in enumerate([CB, changed]):
            mates = pair(f"tag{i}", 1010, 1090, reverse=True)
            a = mates[1]
            a.query_sequence = "A" * 30 + utr_mapping._reverse_complement(barcode + U)
            a.cigarstring = "30M28S"
            records.extend(mates)
        bam(records)
        data = run(region(), "10x", csv=f"barcode\n{CB}\n")
        self.assertEqual(data.X.sum(), 1)
        for choices in [[CB, "G" + CB[1:]], ["G" + CB[1:], CB]]:
            self.assertEqual(barcode_filtering.correct_barcode(changed, set(choices)), changed)

    def test_peak_controls(self):
        from utrcalling.commands.qc.pas_distance import pas_distance
        from utrcalling.core import provenance
        from utrcalling.core.peak_calling.kde import (
            call_peaks_using_kernel_density_estimator as call,
        )

        var = pd.DataFrame(
            {
                "utr_name": ["G", "G"],
                "utr_size": [25, 45],
                "chrom": ["1", "1"],
                "start": [1, 1],
                "end": [50, 50],
                "strand": ["+", "+"],
            },
            index=["x", "y"],
        )
        a = ad.AnnData(sparse.csr_matrix([[99, 1], [0, 0]]), var=var)
        a.obs["grp"] = ["A", "B"]
        self.assertEqual(pc.remove_peaks_below_count(a, 0.05, 0, "grp").var_names.tolist(), ["x"])
        self.assertEqual(
            share_at_frequent_sites(["A", "A"], [2, 99], [True, False]).iloc[0], 2 / 101
        )
        np.testing.assert_array_equal(np.unique(call(np.repeat([50, 150], 5000), 12)), [50, 150])
        Path("genome.fa").write_text(">chr1\n" + "c" * 10 + "aataaa" + "c" * 34 + "\n")
        a.write_h5ad("sites.h5ad")
        pas_distance("sites.h5ad", "out.tsv", "genome.fa", cores=1)
        self.assertEqual(pd.read_csv("out.tsv", sep="\t").pas_distance.tolist(), [9, 29])
        a.var["chrom"] = ["1", "2"]
        a.write_h5ad("sites.h5ad")
        with self.assertRaisesRegex(ValueError, "lacks chromosomes"):
            pas_distance("sites.h5ad", "out.tsv", "genome.fa", cores=1)
        provenance.record(a, utr_end="five_prime")
        a.write_h5ad("sites.h5ad")
        with self.assertRaisesRegex(ValueError, "this matrix holds 5' sites"):
            pas_distance("sites.h5ad", "out.tsv", "genome.fa", cores=1)
        a.X = sparse.csr_matrix([[0.8, 0.2], [0.8, 0.2]])
        with self.assertRaisesRegex(ValueError, "values that are not molecule counts"):
            pc.check_raw_counts(a)
        provenance.record(a, matrix="fractions")
        with self.assertRaisesRegex(ValueError, "fractions"):
            pc.check_raw_counts(a)

    def test_corrected_mappings_and_matrices_cannot_mix_algorithms(self):
        for sample in ("S1", "S2"):
            bam(pair("read_ACGTACGT", 1040, 1090), sample)
        data = run(
            region(f=G5),
            "bulk_5prime",
            "-i --umi-length 8 --umi-error-correction",
            inputs="S1.bam S2.bam",
            csv="sample_id\nS1\nS2\n",
        )
        self.assertEqual(data.X.sum(), 2)
        files = sorted(Path("intermediate").glob("UTR_sizes_counts_*.parquet"))
        base = "count intermediate/utr_reference_regions.parquet -p bulk_5prime -A a.csv -c "
        restored = cli(base + str(files[0]))
        self.assertEqual(restored.uns["utrcalling"]["umi_error_algorithm"], "cap_phospho_ranked_v1")
        old = pd.read_parquet(files[1])
        del old.attrs["mapping_settings"]["umi_error_algorithm"]
        old.to_parquet("old.parquet")
        with self.assertRaises(SystemExit):
            cli(base + str(files[0]) + " old.parquet")
        legacy = cli(base + "old.parquet")
        self.assertNotIn("umi_error_algorithm", legacy.uns["utrcalling"])
        with self.assertRaisesRegex(ValueError, "differ in umi error algorithm"):
            ap.concatenate_adata([legacy, restored])

    def test_concatenation_validates_anchors(self):
        from utrcalling.core import provenance

        bam([aln("one", 1040)])
        first = run(region())
        second = run(region(1021, 1120))
        with self.assertRaisesRegex(ValueError, r"share cell or sample names \(S1\)"):
            ap.concatenate_adata([first, second])
        second.obs_names = ["S2"]
        with self.assertRaisesRegex(ValueError, "coordinates"):
            ap.concatenate_adata([first, second])
        provenance.record(second, matrix="fractions")
        with self.assertRaisesRegex(ValueError, "matrix"):
            ap.concatenate_adata([first, second])

    def test_explicit_references_and_read_layout(self):
        bam([aln("one", 1040)])
        text = region().replace('gene_name "G";', "")
        data = run(
            text, options="--label-batches true", csv="sample_id,batch,treatment\nS1,10,control\n"
        )
        self.assertEqual(data.obs_names.tolist(), ["S1-10"])
        self.assertEqual(data.obs.treatment.tolist(), ["control"])
        self.assertEqual(data.var.gene_name.tolist(), ["G"])
        self.assertEqual(data.uns["utrcalling"]["site_evidence"], "fragment_end")
        with refused(self, "rows of genes.gtf have no transcript_id attribute"):
            run(text.replace('transcript_id "T";', ""))
        run(region() + region(900, 990, gene="H", tx="X").replace("1\tref", "2\tref"))
        bam([aln("R2", 1040, flag=147, mate=1030, tlen=-40, cb=CB + "-1")])
        with refused(self, "S1.bam has no aligned read 1"):
            run(region(f=G5), "5prime10x", "-v 1", csv=f"barcode\n{CB}-1\n")

    def test_extents_across_compatible_matrices(self):
        bam([aln("one", 1040)])
        plain = run(region())
        bam([aln("two", 1081)])
        extended = run(region(), options=EXT)
        extended.obs_names = ["S2"]
        combined = ap.concatenate_adata([plain, extended])
        self.assertEqual(combined.var.annotated_max_size.tolist(), [99, 99])
        self.assertEqual(
            combined.var.in_extension.tolist(),
            [True, False] if combined.var.utr_size.iloc[0] == 109 else [False, True],
        )
        self.assertEqual(set(combined.var.end), {1110})

    def test_intersection_uses_selected_cells(self):
        bam([aln("a", 1040, 0, cb=CB + "-1")])
        bam([aln("b", 1040, 0, cb="G" * 16 + "-1")], "S2")
        data = run(
            region(),
            "standard_10x",
            "-m intersection",
            inputs="S1.bam S2.bam",
            csv=f"barcode,batch\n{CB},1\n{CB},2\n",
        )
        self.assertEqual(data.X.sum(), 0)

    def test_unreliable_mate_span_and_clipped_support(self):
        pair1 = pair("near", 1040, 1120)
        pair2 = pair("clipped", 1040, 1210)
        pair3 = pair("skipped", 1140, 1190)
        for record in pair1:
            record.set_tag("RG", "one")
        bam([*pair1, *pair2, *pair3, aln("orphan", 1045, flag=1, mate=1070)])
        data = run(region(), "bulk_pe", EXT)
        self.assertEqual(data.var.extension.unique().tolist(), [20])
        self.assertEqual(data.X.sum(), 3)
        self.assertEqual(data.var.utr_size.tolist(), [73, 119])
        self.assertEqual(data.X.toarray().tolist(), [[1, 2]])

    def test_mirrored_gene_axis(self):
        from utrcalling.core.process_mapped_reads import _compute_gene_offsets

        frame = pd.DataFrame(
            {
                "start": [1001, 2001],
                "end": [1100, 2100],
                "strand": ["-", "-"],
                "utr_name": ["A", "B"],
            }
        )
        self.assertEqual(_compute_gene_offsets(frame, "five_prime"), {"A": 0, "B": 100})
        self.assertEqual(_compute_gene_offsets(frame, "three_prime"), {"B": 0, "A": 100})
