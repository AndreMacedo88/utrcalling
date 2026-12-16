# Protocols and input files

utrcalling measures each molecule's UTR size from the reads of a BAM file:
where its read ends in the UTR (3' data) or starts (5' data). How to find that
position, and which cell or sample a read comes from, depends on the
sequencing protocol, given with `--protocol-platform` (`-p`) and
`--protocol-version` (`-v`).

## Protocols

| Platform (`-p`) | Data | Read used | UMI | Duplicates | Notes |
| --- | --- | --- | --- | --- | --- |
| `10x` | 3' single-cell, modified 10x Chromium | Read 1 | Yes | keep first | An extended Read 1 reaches the 3' end of the UTR. Versions 2 and 3. |
| `standard_10x` | 3' single-cell, standard 10x Chromium | Read 2 | Yes | keep max | Cell Ranger BAM files, with `CB` and `UB` tags. Keeps each molecule's longest UTR size. Versions 2 and 3. |
| `5prime10x` | 5' single-cell, 10x Chromium | Read 1 | Yes | keep first | `CB` and `UB` tags. Version 1. |
| `smartseq` | 3' single-cell, modified Smart-seq3 | Read 1 | Yes | keep first | An extended Read 1 reaches the 3' end of the UTR. |
| `standard_smartseq` | 3' single-cell, standard Smart-seq3 | Any | No | none | One BAM per cell. Reads from both strands; the read's base furthest toward the polyA counts. |
| `smart-seq_cap` | 5' Cap-seq with Smart-seq3 | Read 1 | Yes | keep first | One BAM per sample. The UMI: the 8 nt (`--umi-length`) after the tag `ATTGCGCAATG`. |
| `smart-seq_cap-readname` | 5' Cap-seq with Smart-seq3 | Read 1 | Yes | keep first | UMIs at the end of the read names, `<read id>_<UMI>`, 8 nt long (`--umi-length`). |
| `bulk_5prime` | Bulk 5' libraries, such as Cap-seq, with UMIs in the read names | Read 1 | Yes | position | One BAM per sample, paired-end, read 1 starting at the RNA's 5' end. The UMI at the end of the read name, `<read id>_<UMI>`, as `umi_tools extract` writes it, of any length (or `--umi-length`). Duplicates are removed per 5' end (see below). |
| `truseq` | Stranded bulk RNA-seq (TruSeq Stranded mRNA) | Any | No | one count per pair | One BAM per sample, single- or paired-end. `--strandedness` `reverse` (default, right for dUTP libraries), `forward` or `unstranded`. |
| `bulk_pe` | Unstranded paired-end bulk RNA-seq (TruSeq RNA v2) | Any | No | fragment | One BAM per sample. Counts each fragment once, at its base furthest toward the polyA, which reaches further into the UTR than one mate. |

`--protocol-version` is 3 by default; `5prime10x` needs 1, and the bulk
protocols take any.

### Which alignments count

Reads must have aligned bases in the region. Skipped reference bases in a
splice junction do not count as overlap. Secondary, supplementary,
QC-failed, unmapped and duplicate-flagged alignments are excluded. For
`standard_10x`, `keep_max` chooses among surviving alignments of a cell
and UMI. Removing duplicate flags can change the selected end. For
`5prime10x` the BAM must contain aligned R1s from proper pairs. A BAM
with only R2 alignments cannot locate the captured 5' starts.

For paired `truseq`, strandedness describes R1. R2 has the opposite
relationship to the RNA. The most distal eligible aligned end of the pair
counts once. For `bulk_pe`, proper pairs on the same reference use the
outer fragment coordinate when the template length is available. Both
protocols use the read group and query name to identify fragments and
count a pair spanning several UTR blocks of one gene once in the block
containing its most distal eligible endpoint. A fragment that could
belong to competing genes is excluded. The resulting position measures
fragment extent and cannot identify the transcript isoform. `standard_smartseq`
counts individual accepted reads, so a pair can contribute twice.

### UMIs and duplicates

PCR makes many reads of each molecule. Protocols with UMIs keep one read per
molecule, and `--dedup-strategy` chooses which reads are copies of one molecule:

- `keep_first`: the reads of a cell (or sample) with the same UMI in a UTR
  are one molecule, and the first read in the BAM file stands for it.
- `keep_max`: the same, but the read that reaches furthest into the UTR
  stands for it (the default of `standard_10x`, whose reads stop short of the
  molecule's end).
- `position`: the reads of a cell (or sample) with the same UMI *at the same
  position* are one molecule.

One UMI per UTR suits single cells, which hold few molecules of each UTR. A
sample of a bulk library can hold more molecules of a UTR than there are UMIs
(4^8 = 65,536 of 8 nt, 16,384 of 7 nt), and molecules that get the same UMI by
chance then count as one: of 20,000 molecules in one UTR, 17,236 would be left
with 8-nt UMIs, 11,550 with 7-nt ones. `position` counts such molecules apart
when they start (5' data) or end (3' data) at different positions, as
`bulk_5prime` does by default. Molecules at the same position that share a UMI
still count once: a position with U distinct UMIs holds about −M ln(1 − U/M) of
them (M, the possible UMIs), 1,008 for 1,000 UMIs of 8 nt.

`smart-seq_cap`, `smart-seq_cap-readname` and `bulk_5prime` take the UMI's
length, `--umi-length` (`any` for any length). Reads without a UMI of that
length are skipped and counted as `no_umi` in the mapping summary (see
[](outputs.md)); utrcalling warns when that is most of them.

### UMI errors

A PCR or sequencing error in a read's UMI makes a new UMI one base away from
the real one, and with duplicates removed per position that copy counts as a
molecule of its own. Bulk 5' libraries sequenced deeply have many: at 0.15%
errors per base, 3% to 20% of the distinct UMIs of a library, and more at 5'
ends with only a few molecules. `--umi-error-correction` removes them. It is
off by default, and works with UMIs of a fixed length (`--umi-length`, up to
12 nt) and `--dedup-strategy position`:

```bash
utrcalling run genes.gtf.gz -a S1.bam S2.bam -A samples.csv -f five_prime_utr \
    -p bulk_5prime --umi-length 8 --umi-error-correction -r -o tss.h5ad
```

At busy 5' ends many real UMIs have a neighbour one base away by chance.
For each UMI with a higher-ranked neighbour, utrcalling weighs two
explanations using models fitted on each BAM file.

- **an error**: its few reads are errors in the reads of its neighbours. The
  error rate per base is measured at 5' ends with 2 to 10 UMIs, from UMIs one
  base away from a UMI with 10 or more reads and at least 10 times theirs
  (0.1% per base when no 5' end has such UMIs, with a warning);
- **a molecule**: one of the 5' end's molecules got this UMI by chance, which
  depends on how many molecules the 5' end has and on how often UMI bases are
  used (synthesised random bases are uneven: each position's base frequencies
  are measured), and it has this many reads.

More reads rank first. Among tied neighbours, the alphabetically earlier
UMI ranks first so only one direction of error is considered. Two reads of
one molecule can split into two singletons after a sequencing error. Two
genuine neighbouring singletons can look identical and may be undercounted.
The model estimates the probability of each UMI being real. UMIs with more
than 10 reads or no higher-ranked neighbour are kept. Each 5' end keeps the round(sum
of the chances) UMIs most likely to be molecules, so that counts stay whole
numbers. In simulated libraries (8-nt UMIs, 0.1% errors per base) the counts
are within 1.5% of the true distinct UMIs, at sparse and busy 5' ends alike.

Since 6.0.1, corrected mappings and matrices record
`umi_error_algorithm=cap_phospho_ranked_v1`. Version 6.0.0 required
strictly more reads. Remap corrected inputs together before combining
different versions. A missing identifier means the rule is unverified.
The model of each BAM file (its error rate, the share of the UMI space its
UMIs use, the UMIs removed) is in the matrix's provenance (see
[](outputs.md)).

UMI collisions are not corrected, with or without this option: molecules of
one position that got the same UMI count once. That matters only at positions
with thousands of molecules: at 5,000 distinct 8-nt UMIs, about 4% of the
molecules are missing, more when the UMI bases are uneven, and more with
shorter UMIs. Correcting it would give fractions of molecules.

For `standard_10x`, `standard_smartseq`, `truseq` and `bulk_pe`, reads can
stop anywhere in the UTR. The most distal aligned base estimates how far
the molecule reaches.
Their sites spread over many more nt than those of 3'-end protocols: give
them a wider bandwidth than the default of 12 (see [](peak-calling.md)).

## Input files

1. **A GTF annotation** of the genome, plain or gzipped. The protocol
   selects `three_prime_utr` or `five_prime_utr`. If that feature is absent,
   utrcalling can classify generic `UTR` rows for the measured end. Supply
   `gene_id` and `transcript_id`. Extension and noncoding analysis also
   require exon rows. Overlapping UTRs on each strand are merged before
   mapping.
2. **BAM files** of the reads aligned to the same genome, sorted by
   coordinate and indexed (a `.bai` next to each). For `standard_10x`, Cell
   Ranger's `possorted_genome_bam.bam`. Read-based endpoints use the
   outermost aligned read base on the measured side. A terminal deletion
   or skipped stretch contributes no read bases.
3. **An annotation table** (CSV) of the cells or samples, `--annotations-file`
   (`-A`). Its other columns go to the count matrix's `.obs`, for example a
   treatment to filter sites by later.

### GTF files with generic UTRs

Check column 3 of the GTF, particularly for GENCODE and Cell Ranger
references. Use the same assembly and chromosome names as your BAM files.
The [GENCODE example](https://www.gencodegenes.org/pages/data_format.html)
uses `UTR` for both ends and includes a stop codon in a UTR interval.

| What you supply to `run` or `map-reads` | Which rows are used |
|---|---|
| Omit `-f` | Use the protocol's end-specific rows when present. Otherwise classify generic rows. |
| `-f UTR` | Classify the generic rows even if the file also contains explicit ends. |
| `-f three_prime_utr` or `-f five_prime_utr` | Require that explicit feature and a matching protocol. |

The two sources are never pooled. If only part of a reference has
end-specific features, inspect which transcripts each source covers.
If the GTF has no rows of the selected feature, the error lists the
feature types it has and, when the file marks its UTRs the other way,
the `-f` that fits.
For a GTF with generic rows only, the usual command works unchanged.

```bash
utrcalling run genes.gtf.gz -a S1.bam -A samples.csv -p truseq -o sites.h5ad
```

For each transcript, utrcalling checks the chromosome, gene ID, transcript
ID and strand. It needs a CDS and a complete `start_codon` for a 5′ end
or `stop_codon` for a 3′ end. Codons can span exon junctions. The stop
can be included in the CDS or annotated separately. Codon bases are
excluded from the resulting UTR. This prevents a shifted boundary even
when the input `UTR` row includes the stop. Each isoform is classified
before overlapping blocks are merged.

Incomplete coding boundaries at the requested end, conflicting codons
and transcripts tagged `bicistronic` are skipped with a warning. A missing
codon at the opposite end does not invalidate a supported boundary.
Check the log and the saved reference or matrix metadata
(`.uns["utrcalling"]`). For generic input, `utr_feature` is `UTR`,
`utr_end` names the selected end, `classified_utr_rows` counts retained
features before merging and `skipped_gtf_records` counts rejected records.
If no usable rows remain, supply an end-specific annotation or a more
complete GTF. A reference with only exons and CDS has no UTR rows to classify.

### The annotation table

utrcalling finds its columns by their names, in any case:

- **A column whose name contains `barcode`**, for the protocols that tell
  cells apart by barcode (`10x`, `standard_10x`, `5prime10x`, `smartseq`):
  the cells to keep. Reads of other barcodes are left out.
- **A column whose name contains `sample_id`**, for the protocols with one BAM
  file per cell or sample (`smartseq`, `standard_smartseq`, `smart-seq_cap`,
  `smart-seq_cap-readname`, `truseq`, `bulk_pe`, `bulk_5prime`): an ID that appears in the
  path of its BAM file, such as `S1` for `aligned/S1.bam` or
  `S1/Aligned.sortedByCoord.out.bam`. Each must match one BAM file.
- **A column whose name contains `batch`**, optional: the batch (or sample) of
  each row, when several BAM files make one experiment. With
  `--label-batches true`, each barcode or sample ID gets its batch appended
  (`AAACCTGAGAAACCAT-1`), so barcodes that recur across batches stay apart.

For modified Smart-seq (`smartseq`), use one BAM per sample. With a
barcode column, the filename must identify the sample and only that
sample's barcode can contribute molecules. The full sheet still determines
whether a one-base correction is unique. An exact match to another sample
or an ambiguous correction is excluded before UMI collapse. Check
`sample_barcode_mismatch` in the mapping summary.

For 10x libraries, prefer a `sample_id` matching a unique BAM path in
addition to `barcode` and `batch`. When each sample has one batch, this
lets the BAMs be supplied in either order. Without a sample identifier,
supply one BAM per batch in order of first appearance in the sheet.
For multiple labelled inputs, a mismatch between the number of BAMs
and distinct batches stops the run.
Integer batches retain their numbers. Other labels are numbered from 1
in order of appearance.

For independent single-well Cell Ranger runs, a local `-1` on each CB is
replaced by the batch suffix when labelling. For an aggregated multi-well
BAM, supply it alone and keep the original GEM-well suffixes in the sheet
(use `--label-batches false` to preserve them directly). Corrected CB tags
use exact matching. For raw sequence barcodes, a single substitution can
be rescued only if exactly one listed barcode matches in the same batch.
This happens before collapsing UMIs. Check the retained cells against the
sheet before comparing conditions.

For example, for 10x data of two samples, one BAM file each:

```text
barcode,batch,sample_id,genotype
AAACCTGAGAAACCAT,1,sample1,wild-type
AAACCTGAGAAACCGC,1,sample1,wild-type
AAACCTGAGAAACCAT,2,sample2,knock-out
```

and for bulk RNA-seq:

```text
sample_id,treatment
S1,control
S2,interferon
```

## UTRs past their annotated ends

Annotations often put a transcript's ends a little inside the real ones. A
read whose 5' end lies upstream of an annotated 5'UTR, or whose 3' end lies
downstream of an annotated 3'UTR, then falls outside every UTR: utrcalling
leaves it out (as `outside_utr` in the mapping summary), and the UTR's sizes
stop at the annotated end. This is common. In a bulk 5' library (capped
reads, Ensembl 104), 5% of the reads that start in or near a 5'UTR started
upstream of it, most within 50 nt: for 1,067 of the 5,358 5'UTRs with at least
100 reads, more than a tenth of their reads, and for some nearly all (the
annotated 5'UTR of the histone gene H2ac23 is 2 nt long, and its start site
lies 30 nt upstream). In 3' 10x data, 7.1% of the 3' ends lay up to 50 nt past
the annotated 3' ends.

`--extend-utrs N` (on `run` and `map-reads`) lets each UTR reach up to N nt
past that end, to count these reads. Off by default: without it, utrcalling
maps to the annotated UTRs, as before.

- **Which end.** The end the protocol's reads mark: the 5' end of 5'UTRs for
  5' protocols, the 3' end of 3'UTRs for 3' protocols. The other end stays,
  so sizes keep their meaning: a site past the annotated end has a size longer
  than the annotated UTR, and `in_extension` in its `.var` row.
- **Which UTRs.** Only those whose end is a transcript's end. A UTR region
  that ends at a splice site, such as the part of a 5'UTR in its second exon,
  stays as it is.
- **What stops it.** An exon of another gene on the same strand (on either
  strand for protocols that count reads of both, such as `bulk_pe`), another
  UTR region (so regions never merge, and the annotated ones keep their names
  and sizes), or the chromosome's end. For protocols that count both
  strands, the extensions of convergent genes share the space between
  their 3' ends, half each. The exons of
  the UTR's own gene do not stop it: a non-coding isoform that starts further
  upstream shows that the gene is transcribed there.
- **Where it stops.** Where the read ends stop continuing the UTR's end: from
  the annotated end outwards, as long as the next position with read ends,
  pooled over the selected cells of all inputs, is at most 20 nt away
  (`--extension-gap`). It takes in the sites that the annotation cuts through
  or just misses, and leaves out the scattered ends further out.
  `--extension-gap none` skips this distance check. Distinct candidate
  ends from the same UMI can support a continuous stretch. The molecule
  contributes once at the preferred eligible end under `keep_first` or
  `keep_max`. For `bulk_pe` an overrun can be placed at the stop only
  when a mate has aligned bases inside the retained interval. A clipped
  endpoint cannot establish its own stop. With `-m intersection`, every
  input must still have a retained molecule in that UTR. With `-s gene`,
  the size filter uses the position along the gene. A read ending near
  the start of a later block can therefore qualify. The same UTR block
  must have support across inputs.

```bash
# Bulk 5' libraries: 5'UTRs reaching up to 500 nt upstream, where the 5' ends go
utrcalling run genes.gtf.gz -a S1.bam S2.bam -A samples.csv \
    -p bulk_5prime --umi-length 8 -f five_prime_utr --extend-utrs 500 -r -o tss.h5ad
```

The following measurements motivated the default gap. They come from
the original development runs, before the alignment and coordinate
corrections. They illustrate how the assays differ. Recheck the gap on
your own libraries, especially when depth varies.

- **3' data** (10x, two mouse SVZ libraries, chromosomes 11 and 19): of the 3'
  ends up to 50 nt past the annotated 3' ends, 43% have a polyadenylation
  signal (AATAAA or ATTAAA) 10 to 35 nt upstream, against 69% inside the
  UTRs. Further out, 9 to 12%, about what any stretch of the genome has: they
  show little evidence of enrichment for this motif. With a gap of 20 nt,
  the extensions take in 98% of the first and almost none of the second
  (a median of 7 nt).
- **5' data** (capped reads, 23 libraries): the extensions take in 91% of the
  5' ends up to 2 kb upstream, a median of 32 nt. What they leave out are
  separate start sites further upstream. Their reads often reach the annotated
  5'UTR, so many are alternative start sites of the same gene, but tag data
  cannot tell them from the start sites of other transcripts. To count them
  too, use `--extension-gap none`. The extensions also take in reads whose
  first base was added at the cap during reverse transcription: it does not
  match the genome and puts the 5' end 1 nt upstream (44% of the reads 1 nt
  upstream of an annotated 5'UTR in one library, against 2% at its start).
  utrcalling counts them where they align, 1 nt past the annotated end;
  without an extension it left them out, even at correctly annotated start
  sites.

Because the stop pools the read ends of all inputs, it depends a little on
which samples are run together, and on their depth: two halves of the same
data (by cell line for 23 bulk 5' libraries, one library each for the 3' data)
placed it within 10 nt of each other for 58% (5') and 84% (3') of the extended
UTRs, but only 1.6% (5') and 3.2% (3') of the molecules in the extensions lay
where they disagreed.
`map-reads` maps the reads up to N nt past each UTR, and `count` decides where
each extension stops, over all the read mappings it is given: give `count`
all the samples at once, and the protocol given to `map-reads`. `process
concatenate` gives each UTR the furthest extension of the matrices it joins.

For 5'- and 3'-end data (`bulk_5prime`, `smart-seq_cap`, `10x`,
`5prime10x`), compare the annotated regions with `--extend-utrs 500`. The read ends of full-length protocols
(`standard_*`, `truseq`, `bulk_pe`) cover the whole transcript, so there the
stop follows the reads' coverage instead, read-through included: use it with
care.

Sites in the extensions are numbered after the other sites of their gene
(`<gene>_<n>-<size>`), so that the annotated sites keep their names. With a
fixed bandwidth they mostly do: on the 23 bulk 5' libraries, 95% of the sites
kept their names and counts (5 nt, linear kernel). A bandwidth rule
(`-b scott`, which `-b optimize` chose for these data) sets each UTR's
bandwidth from all its molecules, so a UTR that gains sites in its extension
gets a slightly wider bandwidth (a median of 6.2 to 7.5 nt here), and its
other peaks can move too: 63% of the sites kept their names.

### Non-coding genes

Non-coding genes, such as lncRNAs, have no UTRs, so utrcalling does not see
the ends of their transcripts. `--include-noncoding` treats the exon that
holds the end the protocol's reads mark as a UTR: the first exon of each
non-coding transcript for 5' protocols, its last exon for 3' protocols, with
sizes counted from its other end, as for UTRs. Their sites have `noncoding` in
the `.var`. By default it takes the transcripts of the biotype `lncRNA`;
`--noncoding-biotypes` chooses others, as the GTF names them
(`transcript_biotype` in Ensembl's, `transcript_type` in GENCODE's). It
leaves out the exons that overlap an exon of a gene with UTRs on the same
strand, so the UTRs of coding genes stay as they are. With `--extend-utrs`,
these exons are extended too.

Protein-coding transcripts without an annotated UTR are not added: most are
incomplete in the annotation (in Ensembl 104 for mouse, 57% of those without a
5'UTR and 77% of those without a 3'UTR are tagged `start_NF` or `end_NF`), so
their annotated ends are not transcript ends.

## Running the pipeline

`utrcalling run` takes the annotation, the BAM files and the table, and writes
a count matrix of UTR sites (see [](outputs.md)):

```bash
# 3' 10x, modified protocol
utrcalling run Mus_musculus.GRCm39.110.gtf.gz \
    --alignments sample1.bam sample2.bam \
    --annotations-file cells.csv \
    --protocol-platform 10x --protocol-version 3 \
    --out counts.h5ad

# Standard 3' 10x, from Cell Ranger
utrcalling run genes.gtf.gz -a outs/possorted_genome_bam.bam -A cells.csv \
    -p standard_10x -v 3 -o counts.h5ad

# Standard Smart-seq3, one BAM per cell
utrcalling run genes.gtf.gz -a cell1.bam cell2.bam cell3.bam -A cells.csv \
    -p standard_smartseq -o counts.h5ad

# Unstranded paired-end bulk RNA-seq, with a wider bandwidth
utrcalling run genes.gtf.gz -a aligned/S1.bam aligned/S2.bam -A samples.csv \
    -p bulk_pe -b 30 -o counts.h5ad

# 5' Cap-seq: the 5' UTRs
utrcalling run genes.gtf.gz -a S1.bam S2.bam -A samples.csv \
    -p smart-seq_cap -f five_prime_utr -r -o capseq.h5ad

# Bulk 5' library with 7-nt UMIs in the read names, duplicates per 5' end
utrcalling run genes.gtf.gz -a S1.bam S2.bam -A samples.csv \
    -p bulk_5prime --umi-length 7 -f five_prime_utr -r -o tss.h5ad

# The same, with the UMI errors removed
utrcalling run genes.gtf.gz -a S1.bam S2.bam -A samples.csv \
    -p bulk_5prime --umi-length 7 --umi-error-correction -f five_prime_utr -r -o tss.h5ad
```

The options that matter most:

| Option | Description |
| --- | --- |
| `--feature / -f` | UTR type, selected from the protocol by default. |
| `--extend-utrs`, `--extension-gap` | Let UTRs reach up to N nt past their annotated end, where the read ends go (see [UTRs past their annotated ends](#utrs-past-their-annotated-ends)). |
| `--include-noncoding`, `--noncoding-biotypes` | Count the ends of non-coding genes too (see [Non-coding genes](#non-coding-genes)). |
| `--summarization-level / -s` | `utr` (default), or `gene` to join the UTRs of each gene. |
| `--raw-sizes / -r` | Output both raw UTR sizes and KDE peaks. |
| `--kde-bandwidth / -b` | KDE bandwidth for peak calling: a number of nt (default: 12), or a rule that sets one per UTR from the spread of its sizes, `scott` or `silverman`, optionally scaled (`scott:0.5`). |
| `--kde-kernel` | KDE kernel: `gaussian` (default), `linear`, `epanechnikov`, `exponential`, `tophat` or `cosine`. With `-b optimize`, several to choose among. |
| `-b optimize`, `--candidates`, `--score`, `--genome`, `--known-sites` | Choose the bandwidth (and the kernel): score each candidate setting by its sites (see `qc score-bandwidths`) and use the best. |
| `--peak-caller` | The method that calls peaks: `kde` (default), or one that a plugin adds. |
| `--strandedness` | Library strandedness for `truseq`: `reverse` (default), `forward`, or `unstranded`. |
| `--umi-length` | Length of the UMIs in nt, or `any`, for the protocols that read them from the read name or after a tag. |
| `--dedup-strategy` | How to remove duplicates by UMI: `keep_first`, `keep_max` or `position` (see above). The default depends on the protocol. |
| `--umi-error-correction` | Remove UMI errors (see above): with `--dedup-strategy position` and a fixed `--umi-length`. Off by default. |
| `--batch-merge-method / -m` | How to merge batches: `union` or `intersection`. |
| `--store-intermediate / -i` | Save intermediate files for resumable workflows. |
| `--label-batches / -L` | `true` to append the batch to cell barcodes or sample IDs. |
| `--cores` | Maximum number of worker processes (default: all cores but one). |

A protocol for data that none of these read can be added without changing
utrcalling: see [](extending.md).
