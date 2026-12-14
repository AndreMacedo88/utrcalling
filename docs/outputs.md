# Output files

## The count matrix

`run` and `count` write a count matrix as an AnnData file (`.h5ad`): cells or
samples are its observations (`.obs`, with the columns of your annotation
table) and UTR sites its variables (`.var`). `.X` is sparse and holds each
cell's molecules at each site. scanpy, anndata and R (with `anndata` or
`zellkonverter`) read it.

```python
import anndata as ad

sites = ad.read_h5ad("counts.h5ad")
sites.var[["gene_name", "utr_name", "utr_size"]].head()
```

With `--raw-sizes` (`-r`), `run` writes two files: the raw UTR sizes, a
column per size that molecules have, to `--out`; and their peaks (sites) to
`<out>_kde.h5ad`. `call-peaks` calls the peaks of raw sizes again, with other
settings (see [](peak-calling.md)).

### Sites

Each site is named `<gene>_<n>-<size>`, such as `TSPAN6_2-816`: the gene's name
(its Ensembl ID if it has none), the site's number within the gene (1 is the
shortest site of the gene's first UTR) and its UTR size in nt. A site keeps
its name through the filtering commands; `process rename-sites` numbers the
remaining ones again. To find sites in code, use the columns of `.var`
rather than the names:

| Column | Holds |
| --- | --- |
| `utr_name` | The UTR: the gene ID, with `_2`, `_3`... for the gene's other UTRs |
| `utr_size` | The site's UTR size in nt: from the UTR's start for 3' data, from its end for 5' data |
| `gene_name`, `name` | The gene's name and ID |
| `chrom`, `start`, `end`, `strand` | The UTR in the genome (1-based, inclusive) |
| `transcript_id` | The transcripts whose UTRs make it |
| `bandwidth` | The UTR's bandwidth, when a rule (`-b scott`) set it |
| `annotated_max_size` | With `--extend-utrs`, the maximum local size before extension, in the protocol's coordinates |
| `extension`, `in_extension` | With `--extend-utrs`: how many nt the UTR reaches past its annotated end (`start` and `end` include them), and whether the site lies there |
| `noncoding` | With `--include-noncoding`: whether the UTR is the end exon of a non-coding gene |

A UTR is a stretch of the genome where the annotation's UTRs of one strand
overlap. A UTR spliced into several exons is several UTRs here (`gene`,
`gene_2`, ...).

### Reading coordinates

For a UTR of length L, `start` and `end` are 1-based inclusive. To locate
a site of size s in genomic coordinates, use the following conversions.

| End measured | Sizes in the interval | Plus strand | Minus strand |
| --- | --- | --- | --- |
| 3' | offsets 0 through L − 1 | start + s | end − s |
| 5' | lengths 1 through L | end − s + 1 | start + s − 1 |

The 3' size filter drops offsets 0 and 1. The 5' protocol applies no such
filter. For example, on a plus-strand 3' UTR spanning 1001 through 1100,
size 99 is the last annotated base. Size 100 needs an extension of at
least 1 nt. For a noncoding terminal exon, the opposite end of the exon
provides the local origin.

At `-s gene`, sizes order sites across the union of a gene's UTR blocks,
starting at the coding side and adding each preceding block's inclusive
length. Alternative exons and coding boundaries can make this order
different from any one transcript's spliced lengths. Use `-s utr` for
genomic positions and local extension flags. Count samples together so
they share the same blocks and offsets.

### How each matrix was made

Every count matrix records in `.uns["utrcalling"]` how it was made: the
utrcalling version, the commands that made it (as typed, the first one making
the matrix), what it holds (`matrix`: `raw_sizes`, `peaks`, `fractions`,
`mean_sizes` or `length_index`), and the settings needed to read it: the
protocol, the `summarization_level`, `utr_end` (where its sizes count from:
`three_prime` or `five_prime`), how duplicates were removed
(`dedup_strategy`, and the `umi_length` of the protocols that take one; with
`--umi-error-correction`, `umi_error_correction` and `umi_error_model`, a
table with a row per BAM file: `error_rate_per_base`,
`default_error_rate_used`, `effective_umi_space_share` and `umis_removed`), the
peak calling (`peak_caller`, `kernel`, `bandwidth`, and the `bandwidth_scores`
of `-b optimize`), how far the UTRs reached past their annotated ends
(`extend_utrs` and `extension_gap`, with `--extend-utrs`), the non-coding
transcripts added (`noncoding_biotypes`, with `--include-noncoding`), how cells were summed into units (`pseudobulk_by`,
`pseudobulk_bins`) and the mapping summary. The `qc` commands read it.
For `standard_10x`, `standard_smartseq`, `truseq` and `bulk_pe`,
`site_evidence = fragment_end` identifies sites inferred from fragmented
RNA. Check these against independent end measurements before interpreting
them as cleavage sites.

```python
sites.uns["utrcalling"]["commands"]
```

## The mapping summary

`run` and `count` write `<out>_mapping_summary.tsv`, with a row per BAM file
and a `total` row (`map-reads` writes the BAM rows to
`intermediate/mapping_summary.tsv`). It answers "why so few molecules?". Each
matrix keeps the summary of the run that made it, also after filtering, and
`process concatenate` joins those of the experiments. Each column counts the
alignments in the UTR regions that one step skipped, or the reads and
molecules it kept:

| Column | Counts |
| --- | --- |
| `alignments` | Alignments in the UTR regions (one overlapping two UTRs counts twice) |
| `unmapped`, `other_mate`, `not_proper_pair` | Skipped: unmapped, the mate the protocol does not use, or not in a proper pair |
| `duplicate_flag`, `secondary` | Skipped alignments marked as duplicates or secondary |
| `supplementary`, `failed_qc` | Skipped supplementary alignments and records failing vendor QC |
| `ambiguous_fragments` | Distinct fragments excluded because they support competing targets, counted once per read group and query name in a BAM |
| `wrong_strand`, `no_aligned_bases`, `outside_utr` | Skipped: on the strand the protocol excludes, without aligned bases, or with their UTR end outside the UTR |
| `no_barcode`, `no_umi` | Skipped: without a cell barcode, or without a UMI the protocol can read (only A, C, G, T and N, and `--umi-length` nt long) |
| `sample_barcode_mismatch` | Modified Smart-seq reads whose barcode fails to identify the BAM's own sample after checking for a unique correction |
| `reads` | Kept, each at a UTR size (`clamped_to_utr_end` of them placed at the UTR's end) |
| `molecules` | Left after removing UMI duplicates (see `--dedup-strategy`) and UMI errors (`--umi-error-correction`), or the second mate of each fragment |
| `molecules_after_merge` | After merging the samples (`-m intersection` keeps the UTRs all samples have) |
| `molecules_after_extension_stop` | With a distance cutoff, molecules retained after cell selection and stopping, including the final intersection if requested |
| `molecules_after_size_filter` | After removing UTR sizes below 2 (3' protocols) |
| `molecules_in_cell_list` | In the cells of the annotation file (10x) |
| `molecules_counted` | In the count matrix |

## Other files

- **Logs**: `run`, `map-reads` and `count` write a log next to `--out`, with
  every message down to debug (`--no-log-file` to skip it). The terminal shows
  messages from `--log-level` up.
- **Intermediate files** (`--store-intermediate`, `-i`): the UTR reference and
  the read mappings, as Parquet files in `./intermediate/`, from which `count`
  can redo the last steps quickly (see [](workflows.md)).
- **Bandwidth scores**: with `-b optimize`, `<out>_bandwidth_scores.tsv`.
- **Differential site usage**: `stats site-usage` writes a table of UTRs,
  `<out>_sites.tsv` and `<out>_settings.json` (see [](site-usage.md)).
