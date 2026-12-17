# Changelog

All notable changes to utrcalling. Versions follow [semantic versioning](https://semver.org):
a new major version can change results or require changes to your command lines.

## [6.3.0] - 2026-12-17

This release changes how errors are reported, not what is counted: counts and
matrices are identical to 6.2.0's.

### Changed

- Errors you can fix end with a short message instead of a Python
  traceback, in every command. Examples are missing or unreadable files,
  files of another kind, unknown protocols, settings that do not fit, and
  columns that a matrix lacks. The message names the file or option and
  says what to do, and the command exits with status 2. A command that
  writes a log file records the message there too. Any other error is a
  bug: it keeps its traceback, followed by where to report it, and exits
  with status 1.
- `run` and `map-reads` check every BAM file (that it exists, is a BAM file
  and has an index) before they read the GTF file. They also check that each
  BAM file shares chromosome names with the GTF before mapping any of them.
- Files are recognised by their content, not their names. A gzipped GTF or
  BED file need not end in `.gz`. A BAM, parquet or h5ad file given in place
  of another kind is named as what it is, as is a GFF3 file given as the
  GTF file. A genome compressed with gzip rather than bgzip gets the command
  that fixes it. A tab-separated annotations file is refused with that
  reason.
- Malformed GTF rows are reported with their line number and what is wrong
  with them.
- When none of a GTF's generic `UTR` rows can be classified for the
  protocol's end, `run` and `map-reads` now stop with a short message
  rather than a traceback. The message says why the rows were left out and
  what the GTF needs.
- Output folders that do not exist yet are created. Before, `run -o
  results/counts.h5ad` without `results/` failed at the end, after all the
  mapping.
- `-l/--log-level` accepts only debug, info, warning and error, in any case.

For library users: the errors keep their built-in types, such as
`ValueError`, so existing `except` clauses keep working. They are now
subclasses of `utrcalling.core.errors.UtrcallingError`. Three of them
changed type:

- A missing `.obs` column in `qc batches` is now a `ValueError`, not a
  `KeyError`.
- `-L true` without a batch column is now a `ValueError`, not a `KeyError`.
- A UTR reference that is neither .parquet nor .pkl is now a `ValueError`,
  not a `RuntimeError`.

## [6.2.0] - 2026-12-16

This release changes only what `run` and `map-reads` report when a GTF
lacks the selected UTR feature. Counts and matrices are identical to 6.1.0's.

### Changed

- When the GTF has no rows of the selected UTR feature, `run` and `map-reads`
  stop with a short error instead of a traceback. The error lists the
  feature types the GTF has. If the file only marks its UTRs the other
  way, it gives the `-f` that fits:
  - GENCODE and Cell Ranger GTFs mark both ends as generic `UTR`. With
    `-f three_prime_utr` or `-f five_prime_utr`, leave out `-f` or use
    `-f UTR`.
  - Ensembl GTFs have end-specific rows. With `-f UTR`, leave out `-f` or
    use the end-specific feature.

## [6.1.0] - 2026-12-15

### Added

- `run` and `map-reads` can read generic `UTR` features in GTF files,
  including GENCODE-style annotations. The protocol selects the measured
  end. Omitting `-f` still prefers the corresponding explicit feature.
  Use `-f UTR` to select the generic rows in a mixed file.
- For each transcript, classification requires a CDS and a complete
  start codon for 5′ measurements or stop codon for 3′ measurements.
  It respects strand, split codons and alternative coding boundaries,
  and removes coding bases from UTRs that include the stop codon.
  Ambiguous or incomplete ends are reported and skipped. If no eligible
  rows remain, use an annotation with explicit ends.
- Generic references and matrices record the selected end, the number
  of classified UTR rows before merging and the number of skipped GTF
  records. Existing end-specific references require no conversion.

## [6.0.1] - 2026-12-15

### Fixed

- Count a paired `truseq` or `bulk_pe` fragment spanning disjoint UTR
  blocks of a single gene once, at its most distal eligible endpoint in
  transcript direction. Version 6.0.0 could discard it as ambiguous.
  Competing genes remain excluded. Remap these protocols from BAMs
  before recounting. The saved reference check now includes gene IDs.
- Restore the 5.5.0 Cap-Phospho-seq ranking for the optional
  `--umi-error-correction`. For neighbouring UMIs with equal read
  counts, the model can consider one an error of the other. This matters
  especially for singleton pairs. Version 6.0.0 required strictly greater
  support. Corrected mappings and matrices now identify the algorithm
  and refuse to combine incompatible settings. Remap corrected libraries
  with one version, then recount and refit peaks together. Runs without
  UMI error correction are unaffected by this change.
- Explain how to check GTF features when a reference supplies generic
  UTRs. Remove the unused RapidFuzz dependency.

## [6.0.0] - 2026-12-15

This release changes how reads are assigned to samples and UTRs, where
sites are placed across exons and how exact permutation tests handle ties.
The same input can produce different counts and site positions even with
UTR extension disabled.

### Breaking changes and migration

- A 3′ block of length L ends at local size L − 1. Its final annotated
  base still counts. The extra base previously accepted beyond the block
  now requires an extension.
- Supplementary and failed-QC alignments are excluded. Inspect the
  `supplementary` and `failed_qc` counters in the mapping summary.
- Omitting `-f` selects the measured end of the protocol. For 5′
  libraries this changes the default from `three_prime_utr` to
  `five_prime_utr`.
- Cap-seq and standard Smart-seq use the matching `sample_id` as the
  observation name when available. Update joins that used BAM paths.

- Use an annotation that distinguishes `three_prime_utr` and
  `five_prime_utr`. A generic `UTR` feature cannot identify the measured
  end. Use indexed BAMs aligned to the same assembly.
- For modified Smart-seq, match each BAM to one sample. Reads carrying
  another sample's barcode are excluded before UMI collapse. Inspect
  `sample_barcode_mismatch` in the mapping summary.
- For multiple labelled 10x libraries, provide a distinct batch per BAM.
  Include the matching `sample_id` for order-independent assignment.
  Supply an aggregated multi-well BAM on its own. Saved mappings check
  which sample each barcode belongs to when you run `count`.
- Remap affected libraries from the original BAMs in a new directory.
  Recount samples together and refit peaks. Gene-level positions now
  include the full length of each preceding UTR block. Compare sites by
  genomic coordinates where possible. Keep older intermediates separate.
- If only the permutation calculation is affected and your site counts
  are valid, rerun the affected tests and multiple-testing correction.
  Revisit downstream comparisons when their inputs change.

### Added

- **`--extend-utrs N` (`run`, `map-reads`)**: let each UTR reach up to N nt past
  its annotated end, to count the reads whose end lies there: past the 5' end
  of 5'UTRs for 5' protocols, past the 3' end of 3'UTRs for 3' protocols, where
  that end is a transcript's end. Annotations often put transcript ends a
  little inside the real ones, and these reads were left out (`outside_utr`).
  An extension never enters the exons of another gene (on either strand for
  protocols that count reads of both) or another UTR. From the annotated
  end outwards, each successive supported position must be within 20 nt of
  the previous one across the selected observations. `--extension-gap none`
  skips this check. The other end of each UTR stays fixed. Sites in the
  extensions have sizes above the
  annotated maximum and are marked in `.var["in_extension"]`. The option
  is off by default. Count all inputs together so that the extension stops
  and peak positions are comparable.
- **`--include-noncoding` (`run`, `map-reads`)**: count the ends of non-coding
  genes, which have no UTRs: the first exon of each non-coding transcript for
  5' protocols, its last exon for 3' protocols, as if it were a UTR
  (`.var["noncoding"]`). lncRNAs by default, other biotypes with
  `--noncoding-biotypes`; exons that overlap a coding gene's are left out.
- Count matrices record `extend_utrs`, `extension_gap` and
  `noncoding_biotypes` in `.uns["utrcalling"]`, and their UTRs' `extension` in
  the `.var`; the mapping summary gains `molecules_after_extension_stop`, the
  molecules left where the extensions stop.

### Fixed

- Count tied fits in exact permutation tests and report unsupported
  contrasts as unestimable. Repeat affected tests and multiple-testing
  correction. Small samples now trigger a warning about the chi-squared
  approximation.
- Select the UTR feature from the protocol. Enforce interval bounds and
  aligned overlap, resolve competing fragments, use the correct mate
  strand, and keep eligible UMI endpoints through the extension stop.
  Excluded cells cannot bridge a gap. Gene-level sizes use full block
  lengths in the direction of the measured end. Intersection checks
  use the requested size scale and require support in the same UTR block
  across inputs. Terminal reference gaps cannot supply a read endpoint.
- Resolve cell identity before UMI deduplication, separate independent
  10x libraries and retain bulk annotations. Tied read counts cannot
  establish a UMI sequencing error.
- Check BAM indexes, contig overlap, annotation features, mapping inputs
  and matrix compatibility. Derive intersections from retained molecules.
  Refuse fractional counts for peak calling and exclude empty groups from
  support. Apply the documented site frequency cutoff and use consistent
  PAS distances on soft-masked genomes.
- Handle pseudobulk identifiers in mean sizes. Reduce memory for sparse
  summaries and time spent counting sites and evaluating deep Gaussian
  densities.

## [5.5.0] - 2026-12-07

UMI error correction for bulk 5' libraries, `--umi-error-correction`. It is
off by default: without it, every protocol gives the same outputs as 5.4.0
(checked file by file on each protocol's test data; only the version in the
provenance record differs).

### Added

- **`--umi-error-correction` (`run`, `map-reads`)**: remove UMI errors, the
  distinct UMIs that a PCR or sequencing error made one base away from a UMI
  of the same 5' end. With duplicates removed per position they count as
  molecules: at 0.15% errors per base, 3% to 20% of the distinct UMIs of a
  bulk 5' library. For each UMI next to one with more reads, utrcalling
  weighs whether its reads are errors of its neighbours or it is a molecule
  that got that UMI by chance, with an error rate, a UMI base composition and
  a distribution of reads per molecule fitted on each BAM file; each 5' end
  keeps the round(sum of the chances) UMIs most likely to be molecules. Unlike
  UMI-tools' "directional" method, it keeps the molecules of busy 5' ends,
  where most UMIs have a neighbour by chance. It needs `--dedup-strategy
  position` (the default of `bulk_5prime`) and a fixed `--umi-length` (up to
  12 nt). Ported from the UMI counting of the Cap-Phospho-seq pipeline: on a
  real library, each 5' end keeps that pipeline's count of real UMIs
  (rounded) at 99.4% of the 5' ends where both see the same UMIs; in
  simulated libraries the counts are within 1.5% of the true distinct UMIs.
  UMI collisions are still not corrected (see the protocols page).
- Count matrices record, with `--umi-error-correction`, `umi_error_correction`
  and `umi_error_model` in `.uns["utrcalling"]`: per BAM file, the error rate
  per base, whether the default rate was used (too few UMIs to measure it,
  with a warning), the share of the UMI space the UMIs use and the UMIs
  removed. The read mappings that `map-reads` stores carry it to `count`.

### Changed

- Settings that a protocol refuses, such as `--dedup-strategy` for a protocol
  without UMIs, end the command with a short error message (exit code 2)
  instead of a Python traceback.

### Fixed

- `tools mean-sizes` failed with anndata 0.14 (released on 2026-12-04, for
  Python 3.13 and later), whose `to_df` cannot hold the repeated UTR names of
  a raw-sizes matrix.

## [5.4.0] - 2026-12-04

UMIs for bulk 5' libraries: the protocol `bulk_5prime`, duplicate removal per
position (`--dedup-strategy position`) and the UMI's length (`--umi-length`).
Existing command lines give the same results, except that
`smart-seq_cap-readname` no longer stops at a read whose UMI is not 8 nt long,
and reads the UMI from the last field of read names with more than one `_`.

### Added

- **Bulk 5' libraries with UMIs in the read names: `-p bulk_5prime`.** One
  BAM file per sample, paired-end, read 1 starting at the RNA's 5' end, the
  UMI at the end of the read name (`<read id>_<UMI>`, as `umi_tools extract`
  writes it), of any length. Duplicates are removed per 5' end, and the
  observations are the annotation's sample IDs.
- **`--dedup-strategy` (`run`, `map-reads`)**: how to remove the duplicates of a
  molecule by its UMI. `position`, new, keeps one read per cell (or sample),
  UMI and position, so that molecules of a UTR that got the same UMI by chance
  count apart. Bulk libraries need it: a sample's UTR can hold more molecules
  than there are UMIs (65,536 of 8 nt), and with one UMI per UTR, a UTR of
  20,000 molecules kept about 17,200 of them. `keep_first` and `keep_max`
  stay the defaults of the protocols that had them.
- **`--umi-length` (`run`, `map-reads`)**: the length of the UMIs, for the
  protocols that read them from the read name or after a tag
  (`smart-seq_cap`, `smart-seq_cap-readname`: 8 by default, as before;
  `bulk_5prime`: any), or `any`. Reads whose UMI has another length are
  skipped and counted as `no_umi` in the mapping summary, with a warning when
  they are most of the reads.
- Count matrices record how duplicates were removed (`dedup_strategy`, and
  `umi_length` for the protocols that take one) in `.uns["utrcalling"]`, also
  when `count` reads stored read mappings.

### Fixed

- `smart-seq_cap-readname` stopped the run at the first read whose UMI was not
  8 nt long (an `AssertionError`), or whose name had no `_` (an `IndexError`).
  Such reads are now skipped and counted as `no_umi`. Neither protocol checks
  UMIs with `assert` any more, which `python -O` leaves out.
- `smart-seq_cap-readname` takes the UMI from the last `_`-separated field of
  the read name, as UMI-tools writes it, instead of the second: read IDs that
  contain `_` gave a wrong UMI. Names of the form `<read id>_<UMI>` give the
  same results as before.

## [5.3.0] - 2026-11-25

Statistics: `utrcalling stats site-usage` tests differential site usage with
any model (conditions, pseudotime, paired designs), on cells or samples, with
permutation p-values and effect sizes; `process pseudobulk` and `tools
length-index` prepare its inputs and measures. Existing command lines and
results do not change.

### Added

- **Differential site usage: `utrcalling stats site-usage`.** Tests which UTRs
  change the use of their sites (3' polyadenylation sites or 5' start sites)
  between conditions, along a trajectory such as pseudotime, or between
  groups, with models written as R-style formulas of the annotation columns
  (`--full "~ C(batch) + bs(pseudotime, df=5)" --reduced "~ C(batch)"`). A
  Dirichlet-multinomial regression of each UTR's site counts, compared by a
  likelihood-ratio test, on cells or samples. It writes a table of UTRs (test,
  status, Benjamini-Hochberg adjusted p-values, precision, effect sizes),
  `<out>_sites.tsv` and `<out>_settings.json`.
  - `--replicates` names each unit's biological replicate. The test refuses
    cell-level p-values of variables that are the same within replicates (a
    condition, a genotype): cells are not independent replicates of those.
  - `--permute` adds a permutation p-value that refits everything for each
    shuffle: within replicates when the tested variables vary within them,
    between replicates (optionally within `--strata`, such as families) when
    they don't. When the distinct permutations are few, all are used and the
    p-value is exact.
  - `--engine drimseq` runs DRIMSeq (Bioconductor) in R on the same design
    matrices, with its estimate of the precision for few samples. R and
    DRIMSeq are optional: install them with `conda install -c conda-forge -c
    bioconda r-base bioconductor-drimseq`, or point `--rscript` at an
    Rscript that has them.
  - Effect sizes from the fitted full model: the change of the length index
    (`delta_length_index`), total variation distance, the largest change of a
    site, and along a numeric variable the range, position and monotonicity
    of the change; each site's proportions; and descriptive correlations of
    each unit's length index and entropy with the variable, optionally on
    counts smoothed over a graph of neighbouring cells (`--smooth-graph`).
  - In Python: `utrcalling.core.stats.site_usage.site_usage`.
  - Checked against the R implementation it ports: p-values ranked alike
    (Spearman 0.995) on 7,900 UTRs of 14,000 single cells, computed in under
    a minute on 30 cores; the DRIMSeq engine reproduces a direct DRIMSeq
    analysis (Spearman 0.99996).
- **`utrcalling tools length-index`**: each cell's (or sample's) length index
  per UTR, the mean scaled rank of its molecules' sites from 0 (shortest) to 1
  (longest), scUTRquant's Weighted UTR Index, and the entropy of site use,
  with each cell's mean over its UTRs (a global length index);
  `--smooth-graph` averages counts over neighbouring cells first.
- **`utrcalling process pseudobulk`**: sums the counts of cells into units per
  sample (`--by`), optionally per bin of a numeric column (`--bins
  pseudotime:3`), keeping the annotations the cells of a unit share and the
  mean of numeric ones.
- A guide to differential site usage in the documentation: which test
  answers which question, what each assumes, and how to prepare the data.
- formulaic (MIT) is a new dependency, for the model formulas.

## [5.2.0] - 2026-11-18

`map-reads` now takes `--cores`, as `run` does. Command lines and results do
not change.

### Added

- `map-reads --cores`: the maximum number of worker processes that map the
  reads, as in `run`. `map-reads` used all cores but one whatever you asked,
  so in a workflow it could take more cores than the rule's threads.

## [5.1.0] - 2026-11-17

utrcalling no longer needs BEDTools: `pip install utrcalling` installs
everything it needs, and the UTR reference, the same as before, is built 5 to
8 times faster. A documentation website, logs with rich, fewer dependencies,
and a fix for macOS. Command lines and results do not change; in Python, a few
functions that wrapped pybedtools are replaced (see below).

### Changed

- **Logs with rich.** In a terminal, the messages show their time and level
  in colour, with rich, which the command line already used. Outside a
  terminal, such as in a workflow's log, they are plain lines that do not
  wrap, as in the log file. coloredlogs, verboselogs and colorama are no longer
  installed. In Python, `module_logger()` returns a standard `logging.Logger`;
  its levels NOTICE and SUCCESS are gone.

- **Fewer dependencies.** scanpy and pympler are no longer installed with
  utrcalling, which never imported scanpy: installs are smaller and faster.
  Install scanpy into the same environment for your analyses, if you use it.

- **No more BEDTools.** utrcalling builds its UTR reference and reads the
  genome without BEDTools, pybedtools or gtfparse, so `pip install utrcalling`
  installs everything it needs. The reference is the same as before (checked
  identical, row by row, on the Ensembl annotations of mouse GRCm38 and GRCm39
  and human GRCh38 and on Cell Ranger's GRCh38 annotation, for both UTR ends),
  and takes 5 to 10 s to build instead of 40 to 60. The polyadenylation signal
  scores and distances read the genome with pysam instead of starting bedtools
  for each UTR. In Python, `utr_reference.read_gtf()` reads GTF files (also
  just the rows of one feature, much faster) and `merge_regions()` merges UTR
  regions as `bedtools merge -s` did; `reduce_regions()` and
  `turn_utr_bed_to_dataframe()` are gone. Functions that took a pybedtools
  BedTool of the genome take its path, or the FASTA opened with pysam (a
  BedTool still works).

### Added

- **A documentation website**,
  [utrcalling.readthedocs.io](https://utrcalling.readthedocs.io), for the
  latest release and for the code on main: installation, a quickstart, the protocols and the annotation
  table each needs, the output files, choosing the peak calling for your data,
  from sites to analysis, quality control, use in workflows, extending
  utrcalling, and every command and Python function. The README is now a short
  introduction that links to it.

### Fixed

- **macOS.** Mapping reads, calling peaks and scoring bandwidths failed on
  macOS unless `--cores` was given: macOS cannot tell a process which cores it
  may use. utrcalling now uses all cores but one there.

### Development

- **pre-commit** formats and lints each commit with the ruff that CI uses
  (`pip install --group dev`, then `pre-commit install`), and fixes file
  endings and trailing spaces.
- **Dependabot** proposes updates of the GitHub Actions that CI and releases
  use, once a month.
- **CI tests Python 3.11 to 3.14**: the oldest version that utrcalling
  supports, the recommended 3.12, and the newest two.
- **CONTRIBUTING.md** explains how to set up, check and propose changes, and
  CI builds the documentation with warnings as errors.

## [5.0.0] - 2026-11-17

Peak calling for 5' data, scores that choose the peak calling for your data,
extension points for methods of your own, and quality control tables. The
commands are renamed and grouped: command lines written for 4.0.0 need the new
names, while those from before 4.0.0, as in the paper's workflows, keep
working. The default peak calling (a Gaussian of 12 nt) gives the same sites as
before.

### Changed (breaking)

- **Commands renamed and regrouped**, so that each name says what the command
  does. The pipeline commands are `run`, `map-reads` and `count` (`run` in two
  steps) and `call-peaks`. `process` prepares the count matrix and the new
  `tools` group computes the measures to analyse from it, in the order of an
  analysis, like scanpy's `pp` and `tl`:

  | 4.0.0 | Now |
  | --- | --- |
  | `prepare-reference-and-map-reads` | `map-reads` |
  | `call-peaks` | `count` |
  | `bandwidth call-peaks` | `call-peaks` |
  | `process filter` | `process filter-sites` |
  | `process select-alternative` | `process keep-multi-site` |
  | `process rename` | `process rename-sites` |
  | `process to-fractions` | `tools to-fractions` |
  | `process mean-sizes` | `tools mean-sizes` |
  | `bandwidth score` | `qc score-bandwidths` |

  The names of 4.0.0 no longer work. The names from before 4.0.0 still do,
  as in the paper's workflows: `call-peaks` with read mappings (`-c`) runs
  `count`.
- The command modules moved from `utrcalling.tools` to `utrcalling.commands`,
  with a subpackage per group.
- In Python, peak calling moved from `utrcalling.core.protocols` to the
  package `utrcalling.core.peak_calling`, a module per part: `kde`
  (`call_peaks_using_kernel_density_estimator`), `callers` (`get_caller`),
  `bandwidth_rules`, `scores` and `settings`. An unknown peak-calling method
  raises a ValueError that lists the known ones, as every name does (it was a
  NotImplementedError).
- `qc pas-distance` and `qc score-bandwidths` write tab-separated tables
  instead of joblib files, which only Python could open. `pas-distance` has a
  row per site: its molecules, nearest hexamer and distance (weight the
  distances by the molecules for their distribution over molecules).
  `score-bandwidths` has a row per kernel and bandwidth: a column per score,
  the sites and the sites per UTR, and takes `-H/--hamming` (1 by default, as
  before). By default it scores 4, 6, 8, 10, 12, 15 and 20 nt for 3' data
  (before: 1, 7, 12 and 15). In Python,
  `peak_calling_anndata.pas_distance_table()` and `score_bandwidths()` return
  these tables.

### Added

- **Peak calling for 5' data.** Transcription start sites are exact to the
  nucleotide, and conditions can shift them by a few nt, which the 3' default
  (a Gaussian of 12 nt) joins. The README describes how to choose the peak
  calling of 5' data by the initiator at its peaks, and the settings that
  Eugenia Guerrero Aruffo found best for interferon-treated neural stem cells
  in her master's thesis (2026): the linear kernel, half of Scott's bandwidth
  per UTR, UTRs with 500 molecules or more, and sites filtered per treatment.
  The pieces follow.
- **Kernels for peak calling.** `--kde-kernel` chooses the kernel of the KDE
  that calls the peaks, in `run`, `count`, `call-peaks`, `qc peaks` and
  `qc score-bandwidths`: `gaussian` (the default, as before), `linear`,
  `epanechnikov`, `exponential`, `tophat` or `cosine`, as scikit-learn defines
  them. The linear kernel keeps the peaks on the sizes where the molecules
  are, as transcription start sites need: Eugenia Guerrero Aruffo chose it for
  5' Cap-seq data in her master's thesis (2026). For all kernels but the
  Gaussian and the exponential, the bandwidth is the kernel's half-width. The
  count matrices record the kernel, and `qc report` shows it.
- **Bandwidth rules.** Besides a number of nt, the bandwidth of `run` and
  `count` (`--kde-bandwidth`, now also `-b`) and of `call-peaks`, `qc peaks`
  and `qc score-bandwidths` (`-b`) can be a rule that sets each UTR's from the
  spread of its molecules' sizes, narrower as they grow in number: `scott`
  (SD x n^-1/5, the default of SciPy's gaussian_kde) or `silverman` (0.9 x
  min(SD, IQR/1.34) x n^-1/5, as R's `bw.nrd0`, which several sites in a UTR
  inflate less), optionally scaled, as in `scott:0.5`. The sites keep their
  UTR's bandwidth in `.var["bandwidth"]`, and `qc peaks` shows it. `call-peaks`
  names its files after the rule and the kernel unless it is the Gaussian
  (`peaks_bw12.h5ad`, `peaks_linear_bwscott0.5.h5ad`), and takes bandwidths
  that are not whole numbers (`-b 7.5`). For 5' Cap-seq data of
  neural stem cells treated with interferon, Eugenia Guerrero Aruffo found
  `scott:0.5` with the linear kernel best.
- **A bandwidth score for 5' data.** `qc score-bandwidths` scores the
  peaks of 5' data by the initiator: per UTR, the share of molecules at
  frequent peaks with a pyrimidine at -1 and a purine at +1 (the start site),
  where RNA polymerase II starts most transcripts. Smoothing that moves a peak
  off the start site loses it: on 5' Cap-seq data, 42% of the raw molecules
  start at such a pair, 22% of the Gaussian peaks of 12 nt, and 60% of the
  linear peaks of about 2 nt. Eugenia Guerrero Aruffo proposed this measure
  in her master's thesis (2026). The command picks the score by the matrix's
  UTR end (`--utr-end` for matrices before 5.0.0, which count as 3'), scores
  1 2 3 5 8 12 nt and Scott's and Silverman's rules by default for 5' data,
  and takes `--kde-kernel`. For 3' data it now searches the PAS hexamers of
  each UTR once, not once per bandwidth, and matches chromosomes with or
  without "chr", as the 5' score does; UTRs on chromosomes that the genome
  lacks no longer crash it, but are left out.
- **`-b optimize`** in `run`, `count` and `call-peaks` chooses the bandwidth
  for the data: it scores the `--candidates` (by default those of
  `qc score-bandwidths` for the data's UTR end) against the `--genome`, calls
  the peaks with the best, and writes the scores to
  `<out>_bandwidth_scores.tsv`; the matrix records them. `run` checks the
  genome before mapping any read. The default bandwidth stays 12 nt.
- **A known-sites score.** `--score known-sites --known-sites BED` scores
  settings by the share of molecules at sites within `--window` nt (10 by
  default) of the known sites of a database of the same genome assembly, such
  as refTSS for 5' data or PolyASite for 3' data, matched as `qc known-sites`
  matches them. It needs no genome. A database knows clusters of sites, so the
  score compares settings at the scale of the clusters: smoothing that joins
  the sites of a cluster raises it. For 5' data, the initiator stays the
  default.
- **Several kernels and scores in one call.** `qc score-bandwidths` scores
  each bandwidth with each `--kde-kernel` given, and by each `--score` given,
  in one table: a row per kernel and bandwidth, a column per score.
  `-b optimize` chooses the kernel too, when given several (`--kde-kernel
  gaussian linear`), by the first `--score`. `call-peaks` writes a file per
  kernel and bandwidth.
- **Extension points.** Scores of peak-calling settings, peak callers,
  bandwidth rules and protocols are registered by name, so new ones work in
  every command that takes one, like utrcalling's own: from another package,
  as an entry point of the groups `utrcalling.scores`,
  `utrcalling.peak_callers`, `utrcalling.bandwidth_rules` and
  `utrcalling.protocols`, or registered in a notebook. A score is a subclass
  of `SiteScore`; it says which UTR ends it scores and which files it needs,
  which the commands check before any work. `docs/extending.md` shows how,
  with an example of each, and the test suite runs its examples.
- **`--peak-caller`** in `run`, `count`, `call-peaks`, `qc peaks` and
  `qc score-bandwidths` chooses the method that calls peaks: `kde`, the
  default and utrcalling's own, or one that a plugin adds. The matrices record
  it.
- **Peak stability.** `qc peaks --bootstrap N` draws each UTR's molecules
  again, with replacement, N times, calls their peaks, and gives each peak the
  share of draws in which it comes back within its UTR's bandwidth. Peaks of
  few molecules, or on the flank of a larger one, come back less often. It
  compares the peaks of a setting, not settings: wider bandwidths make every
  peak more stable. `--seed` makes the draws the same each time. Eugenia
  Guerrero Aruffo proposed it in her master's thesis (2026).
- **`process filter-sites -g COLUMN`** counts per group of cells (a column
  of the annotations, such as a treatment) and keeps a site that passes the
  threshold in at least one group: a site that a condition raises stays,
  though it is a small share of all counts. Eugenia Guerrero Aruffo filtered
  5' sites so, by IFN treatment, with `-t 0.1 -m 10`. Without `-g`, nothing
  changes.
- **`process filter-utrs -m N`** keeps the UTRs with at least N molecules
  over all cells, whose sites are surer. Peak calling keeps every molecule of
  a UTR, so it keeps the same UTRs before and after `call-peaks`. Eugenia
  Guerrero Aruffo kept the 5' UTRs with 500 molecules or more.
- **`tools site-sequences`** writes the genome sequence around each site,
  as FASTA for motif tools (for a `.fa`, `.fasta` or `.fna` output) or as a
  table, for `--upstream` and `--downstream` nt (50 each by default).
  Positions count from the transcript's end, as each field numbers them: for
  5' data, +1 is the transcription start site; for 3' data, -1 is the
  cleavage site. `utr` instead of a number reads to the end of the site's UTR,
  so `--upstream 0 --downstream utr` gives the 5' UTR that each start site
  makes, and `--upstream utr --downstream 0` the 3' UTR that each cleavage site
  makes. In Python, `genome.site_sequences()` returns the table.
- **Quality control commands**, which write tables and leave the count
  matrices unchanged:
  - `qc report`: a row per count matrix of any step, with what it holds and
    the steps that made it, its cells, sites, UTRs and molecules, per-cell
    medians, multi-site UTRs, the depth correlation and the mapping summary.
    `--multiqc` adds the header that MultiQC reads.
  - `qc cells`: per cell, its molecules, sites, measured and multi-site UTRs,
    and its relative UTR size; the log gives the correlation of the relative
    size with the molecules, which shows whether UTR sizes follow depth.
  - `qc batches -g COLUMN`: per group of cells (batch, sample), the sites no
    other group has; per pair of groups, the correlation and difference of
    their site usage.
  - `qc known-sites`: each site's distance to the nearest known site of a BED
    file, such as the PolyASite 2.0 clusters or refTSS (a first line of column
    names, as refTSS's files have, is skipped).
  - `qc priming`: flags the sites that the genome around them could explain
    as priming artefacts. For 3' data, internal priming: 6 A's in a row, or 7
    in 10 nt, in the genome after the site. For 5' data, strand invasion: the
    genome before the site like the template-switching oligo's 3' end (the
    rule of Tang et al. 2013), with the oligo of the matrix's protocol or
    `--tso`.
  - `qc peaks`: the peaks a bandwidth calls from raw sizes, with their
    molecules, share of their UTR and the spread of the raw sizes they collect.
- **Mapping summary.** `run` and `count` write `<out>_mapping_summary.tsv`:
  per BAM file, the alignments in the UTR regions that each check skipped
  (wrong strand, outside the UTR, no barcode, ...) and the reads and molecules
  left; in total, the molecules left after merging the samples, the size
  filter and the cell list, and those counted. `map-reads` writes the BAM rows
  to `intermediate/mapping_summary.tsv`, and `count` reads them back from the
  stored read mappings. Each matrix keeps the summary (`process concatenate`
  joins those of the experiments). The log's mapping statistics use the same
  names.
- Every count matrix records how it was made, in `.uns["utrcalling"]`: the
  utrcalling version, the commands that made it, what it holds (raw sizes,
  peaks, fractions or mean sizes), the KDE bandwidth, the protocol, the
  summarization level and the end of the UTR its sizes count from. The QC
  commands read it.

### Fixed

- **Peak calling on densities with flat stretches.** Each peak took the
  molecules below the next local minimum in order, which assumes that maxima
  and minima alternate. Where the density was flat (a flat top, or a step on a
  slope), they did not: molecules went to the wrong peak, some to none, and
  peaks fell at sizes without molecules. Peaks are now the local maxima (a flat
  top once, at its middle; a step is not a peak), and two neighbouring peaks
  split at the lowest point between them. The Gaussian density of earlier
  versions practically never has flat stretches: its peaks are unchanged
  (identical on every UTR of the 3' and 5' data sets we checked). The new
  kernels have many, as Eugenia Guerrero Aruffo found in her master's thesis
  (2026).
- `call-peaks` (`call-peaks-different-bandwidths` before) and the bandwidth
  scores crashed on a matrix with a UTR without molecules, for example after
  keeping only some of the cells. Such a UTR now has no sites.

## [4.0.0] - 2026-11-05

Site names and PAS distances change, three commands are gone, and the command
line has a new structure. Other command lines written for 3.x keep working.

### Changed (breaking)

- **Site names.** Every output names its sites `<gene>_<n>-<size>`, for example
  `TSPAN6_2-816`: raw sizes, KDE peaks, and the outputs of `bandwidth call-peaks`
  and `process concatenate`. Genes without a name use their Ensembl ID, and names
  are always unique. Before, the same site had different names depending on the
  command (`ENSG00000000003-816`, `TSPAN6_pA2`), and genes without a name gave
  duplicate names. To find sites in code, use the `utr_name`, `utr_size` and
  `gene_name` columns of `.var` rather than the names. `process rename`
  (`generate-names`) now only renumbers the sites after filtering.
- **PAS distances** (`qc pas-distance`, `bandwidth score`, and
  `peak_calling_anndata.pas_distance` in Python) are the UTR size minus the end
  of the nearest hexamer, on both strands. Before, distances on the minus strand
  had the wrong sign, and a hexamer 10 to 30 nt upstream was preferred over the
  nearest one.
- `--protocol-version` defaults to 3 instead of 2 in `run`, `call-peaks` and
  `prepare-reference-and-map-reads`. Pass `-v 2` for 10x v2 data.
- Removed commands: `split-train-test` and `subset-experiments` (each a line or
  two of Python with scikit-learn or anndata), and `run-tests` (use `pytest`; see
  the README).
- `-s/--summarization-level` accepts only `utr` and `gene`. `transcript` used to
  give UTR-level output without a warning.
- `prepare-reference-and-map-reads` requires `-A/--annotations-file`; it crashed
  without one.
- `call-peaks` takes the UTR reference as `.parquet` (or `.pkl` from older
  versions); a `.bed` reference used to crash it.
- In Python, `peak_calling_anndata.estimate_best_bandwidth()` takes the genome
  as its second argument.

### Added

- **Commands grouped by purpose.** Next to the pipeline commands, `process`
  holds the commands that filter and convert count matrices (`filter`,
  `select-alternative`, `rename`, `to-fractions`, `mean-sizes`,
  `concatenate`), `qc` the quality control (`pas-distance`), and `bandwidth` the
  choice of KDE bandwidth (`score`, `call-peaks`). The old command names still
  work; the README lists them.
- **Clearer help.** `--help` groups each pipeline command's options by topic.
  Options are spelled with hyphens (`--kde-bandwidth`); the underscore spelling
  still works. The values of `-m` and `-L` are now checked before anything runs.
- The `bulk_pe` protocol, for unstranded paired-end bulk RNA-seq: it counts each
  fragment once, at its polyA-distal base.

### Fixed

Results:

- `--kde-bandwidth` had no effect without `--raw-sizes`: peaks always used a
  bandwidth of 12.
- KDE peaks at UTR size 0, which 5' protocols can produce, lost their molecules
  to the UTR's last peak.
- `peak_call_anndata` in Python swapped counts between peaks when a UTR's sites
  were not sorted by size. The commands always sorted them first.
- Reads without an observation ID were counted as a cell named "nan". They now
  raise an error.

Crashes and silent failures:

- `prepare-reference-and-map-reads` crashed on every run, and
  `concatenate-experiments` on the h5ad files that utrcalling writes.
- `check-distance-to-pas` crashed when no UTR had a PAS hexamer, and
  `estimate-best-bandwidth` did not pass the genome to the hexamer search.
- `--cores 0` crashed when mapping several BAM files.
- `run` and `call-peaks` could exit without error but without writing their
  output, and `-i` crashed on tables that parquet cannot store (they are now
  written as CSV).
- `generate-names` wrote `<out>_1.h5ad` when its output existed, so the next
  step read the old file.
- Integer sample IDs in the annotation file broke sample name resolution, and
  batch columns under pandas 3 and reads without aligned bases crashed the
  pipeline.
- Missing annotations, a missing `sample_id` column and unknown peak-calling
  methods now give clear errors.
- Importing utrcalling hid the FutureWarnings of all other code in the process.

### Installation

- `pyproject.toml` holds all package metadata and dependency ranges; `setup.py`
  and `requirements.txt` are gone. Requires rapidfuzz 3.1 or newer and
  Cyclopts 5.
- `environment.yml` creates a working conda environment (Python 3.12), and
  `envs/utrcalling-frozen.yml` the exact versions the tests passed with.
- Licensed under BSD-3-Clause, with a `LICENSE` file, and citable through
  `CITATION.cff` and Zenodo.
- Tests run with pytest. CI runs them in both environments, with 100% branch
  coverage, ruff and mypy.

## [3.1.10] - 2026-10-27

First release archived on Zenodo (published under the tag `v1.0.0` by mistake;
`v3.1.10` marks the same commit). Earlier versions have no changelog.
