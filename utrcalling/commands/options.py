"""Command-line options shared by the pipeline commands.

`run`, `map-reads` and `count` take many of the same
options. Each alias below carries the option's flags, help panel and help text,
so the three commands describe them the same way.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal, get_args

from cyclopts import Group, Parameter, Token

from utrcalling.core.errors import SettingsError, UtrcallingError
from utrcalling.core.peak_calling.settings import (
    CANDIDATE_BANDWIDTHS,
    OPTIMIZE,
    PEAK_CALLERS,
    SCORES,
    Bandwidth,
    Kernel,
    check_kernel,
    parse_bandwidth,
)

if TYPE_CHECKING:
    import pandas as pd

    from utrcalling.core.protocol import Protocol
    from utrcalling.core.utr_extension import Extension as UtrExtension
    from utrcalling.core.utr_reference import Noncoding

# Help panels of the pipeline commands, in this order.
INPUTS = Group("Inputs", sort_key=0)
PROTOCOL = Group("Protocol and samples", sort_key=1)
PEAK_CALLING = Group("Peak calling", sort_key=2)
OUTPUT = Group("Output and resources", sort_key=3)


def truth_value(type_: object, tokens: Sequence[Token]) -> bool:
    """Read true/false, yes/no or 1/0 in any case, as in `-L True`."""
    text = tokens[0].value
    if text.lower() in ("true", "yes", "1"):
        return True
    if text.lower() in ("false", "no", "0"):
        return False
    raise ValueError(f"expected true or false, got {text!r}")


def bandwidth(type_: object, tokens: Sequence[Token]) -> Bandwidth:
    """Read a KDE bandwidth: a number of nt, or a rule such as scott:0.5."""
    return parse_bandwidth(tokens[0].value)


def bandwidths(type_: object, tokens: Sequence[Token]) -> tuple[Bandwidth, ...]:
    """Read one or more KDE bandwidths, where 0 keeps the raw sizes."""
    return tuple(parse_bandwidth(token.value, allow_zero=True) for token in tokens)


def candidate_bandwidths(type_: object, tokens: Sequence[Token]) -> tuple[Bandwidth, ...]:
    """Read one or more KDE bandwidths to call peaks with (not 0)."""
    return tuple(parse_bandwidth(token.value) for token in tokens)


def kernels(type_: object, tokens: Sequence[Token]) -> tuple[str, ...]:
    """Read one or more KDE kernels, in any case."""
    return tuple(dict.fromkeys(check_kernel(token.value.lower()) for token in tokens))


def peak_caller(type_: object, tokens: Sequence[Token]) -> str:
    """Read the name of a peak caller, in any case."""
    return PEAK_CALLERS.check(tokens[0].value)


def scores(type_: object, tokens: Sequence[Token]) -> tuple[str, ...]:
    """Read the names of one or more scores, in any case."""
    return tuple(dict.fromkeys(SCORES.check(token.value) for token in tokens))


def bandwidth_or_optimize(type_: object, tokens: Sequence[Token]) -> Bandwidth:
    """Read a KDE bandwidth, or optimize."""
    text = tokens[0].value
    return OPTIMIZE if text.strip().lower() == OPTIMIZE else parse_bandwidth(text)


def bandwidths_or_optimize(type_: object, tokens: Sequence[Token]) -> tuple[Bandwidth, ...]:
    """Read one or more KDE bandwidths (0 keeps the raw sizes), or optimize alone."""
    if any(token.value.strip().lower() == OPTIMIZE for token in tokens):
        if len(tokens) > 1:
            raise ValueError("optimize chooses among the --candidates: give it alone")
        return (OPTIMIZE,)
    return bandwidths(type_, tokens)


# `--umi-length any`: UMIs of any length.
ANY_LENGTH = "any"


def umi_length(type_: object, tokens: Sequence[Token]) -> int | str:
    """Read a UMI length: a whole number of nt, 1 or more, or any."""
    text = tokens[0].value.strip().lower()
    if text == ANY_LENGTH:
        return ANY_LENGTH
    if not text.isdigit() or int(text) < 1:
        raise ValueError(f"expected a number of nt (1 or more) or any, got {tokens[0].value!r}")
    return int(text)


def umi_settings(
    umi_length: int | str | None,
    dedup_strategy: str | None,
    umi_error_correction: bool = False,
) -> dict[str, int | str | bool | None]:
    """The --umi-length, --dedup-strategy and --umi-error-correction given, as protocol.create takes them.

    Leaves out those not given, so that the protocol's own defaults apply;
    `any` becomes None, any length.
    """
    given: dict[str, int | str | bool | None] = {}
    if umi_length is not None:
        given["umi_length"] = None if umi_length == ANY_LENGTH else umi_length
    if dedup_strategy is not None:
        given["dedup_strategy"] = dedup_strategy
    if umi_error_correction:
        given["umi_error_correction"] = True
    return given


def nt_or_zero(type_: object, tokens: Sequence[Token]) -> int:
    """Read a number of nt, 0 or more."""
    text = tokens[0].value
    if not text.isdigit():
        raise ValueError(f"expected a number of nt (0 or more), got {text!r}")
    return int(text)


def extension_gap(type_: object, tokens: Sequence[Token]) -> int | str:
    """Read a gap of 1 nt or more, or none."""
    text = tokens[0].value.lower()
    if text == "none":
        return text
    if not text.isdigit() or int(text) < 1:
        raise ValueError(f"expected a number of nt (1 or more) or none, got {tokens[0].value!r}")
    return int(text)


def utr_extension(
    extend_utrs: int,
    extension_gap: int | str | None,
    protocol_: Protocol,
    alignments: Sequence[str],
) -> UtrExtension | None:
    """The --extend-utrs and --extension-gap given, as the UTR reference takes them.

    None for 0: the annotated UTRs. The chromosome lengths come from the first
    BAM file's header.

    Raises:
        SettingsError: If --extension-gap is given without --extend-utrs.
    """
    from utrcalling.core import utr_extension as extension

    if extend_utrs == 0:
        if extension_gap is not None:
            raise SettingsError("--extension-gap needs --extend-utrs: no UTR is extended.")
        return None
    if extension_gap is None:
        gap: int | None = extension.DEFAULT_GAP
    else:
        gap = None if extension_gap == extension.NO_GAP else int(extension_gap)
    return extension.Extension(
        length=extend_utrs,
        utr_end=protocol_.utr_end,
        both_strands=protocol_.check_strand_matches("+", "+")
        and protocol_.check_strand_matches("-", "+"),
        chromosome_lengths=extension.chromosome_lengths(alignments[0]),
        gap=gap,
    )


def noncoding_ends(
    include_noncoding: bool, noncoding_biotypes: Sequence[str] | None, protocol_: Protocol
) -> Noncoding | None:
    """The --include-noncoding and --noncoding-biotypes given, as the UTR reference takes them.

    Raises:
        SettingsError: If --noncoding-biotypes is given without --include-noncoding.
    """
    from utrcalling.core import utr_reference

    if not include_noncoding:
        if noncoding_biotypes is not None:
            raise SettingsError(
                "--noncoding-biotypes needs --include-noncoding: no non-coding gene is added."
            )
        return None
    if noncoding_biotypes is None:
        return utr_reference.Noncoding(utr_end=protocol_.utr_end)
    return utr_reference.Noncoding(utr_end=protocol_.utr_end, biotypes=tuple(noncoding_biotypes))


def selected_feature(feature: str | None, protocol: Protocol) -> str:
    """Select the GTF feature for the measured end, rejecting reversed ends."""
    expected = f"{protocol.utr_end}_utr"
    if feature in ("five_prime_utr", "three_prime_utr") and feature != expected:
        ends = {"three_prime": "3'", "five_prime": "5'"}
        raise SettingsError(
            f"-f {feature} gives {ends[feature.removesuffix('_utr')]} UTRs, and "
            f"{type(protocol).__name__} reads mark {ends[protocol.utr_end]} ends: leave out "
            f"-f/--feature, or use -f {expected}."
        )
    return feature or expected


def reference_regions(
    gtf: str,
    feature: str | None,
    protocol_: Protocol,
    store: bool,
    extension: UtrExtension | None,
    noncoding: Noncoding | None,
) -> pd.DataFrame:
    """The UTR reference of `run` and `map-reads`, for the --feature given.

    Without --feature, the protocol's end-specific rows, or its end of the
    generic UTR rows if the GTF has none; with -f UTR, the generic rows.

    Raises:
        SettingsError: If --feature is for the other end.
        utr_reference.MissingFeatureError: If the GTF has no rows of it; the
            message names the --feature that fits the GTF.
    """
    from utrcalling.core import core

    generic = feature is None or feature.casefold() == "utr"
    return core.prepare_utr_reference_regions(
        gtf,
        selected_feature(feature, protocol_),
        store=store,
        extension=extension,
        noncoding=noncoding,
        generic_utr_end=protocol_.utr_end if generic else None,
    )


def create_protocol(platform: str, version: int, **settings: Any) -> Protocol:
    """protocol.create, whose refusals of the settings become SettingsError.

    Raises:
        SettingsError: If a BAM file is given twice, or the protocol refuses
            its settings, such as --dedup-strategy for a protocol without UMIs.
        InputError: If the annotations file is missing or unreadable.
    """
    from pathlib import Path

    from utrcalling.core import protocol

    paths = settings.get("alignments", [])
    resolved = [Path(path).resolve() for path in paths]
    repeated = next(
        (path for path, full in zip(paths, resolved, strict=True) if resolved.count(full) > 1), None
    )
    if repeated is not None:
        raise SettingsError(
            f"-a/--alignments gives {repeated} more than once: give each BAM file once."
        )
    try:
        return protocol.create(platform, version, **settings)
    except UtrcallingError:
        raise
    except ValueError as error:
        raise SettingsError(str(error)) from error


def lowercase_choice(type_: object, tokens: Sequence[Token]) -> str:
    """Read one of the Literal *type_*'s values in any case, as in `-s UTR`."""
    text = tokens[0].value
    choices = get_args(type_)
    if text.lower() not in choices:
        raise ValueError(f"expected one of {', '.join(choices)}, got {text!r}")
    return text.lower()


Alignments = Annotated[
    list[str],
    Parameter(
        name=("--alignments", "-a"),
        consume_multiple=1,
        group=INPUTS,
        help=(
            "BAM files with the aligned reads, sorted and indexed (with a .bai file next "
            "to each). Give one per sample or batch if you will compare them later."
        ),
    ),
]
AnnotationsFile = Annotated[
    str,
    Parameter(
        name=("--annotations-file", "-A"),
        group=INPUTS,
        help=(
            "Table (.csv) with your experiment's information, such as cell barcodes, "
            "sample IDs and batches."
        ),
    ),
]
Feature = Annotated[
    str,
    Parameter(
        name=("--feature", "-f"),
        group=INPUTS,
        help="GTF feature for the protocol's end. Prefer explicit three_prime_utr or five_prime_utr, then classify generic UTR rows. Use -f UTR to force classification.",
    ),
]

ExtendUtrs = Annotated[
    int,
    Parameter(
        group=INPUTS,
        converter=nt_or_zero,
        help=(
            "Let each UTR reach up to N nt past its annotated end, to count the reads that end "
            "there: past the 5' end for 5' protocols, past the 3' end for 3' protocols, where "
            "that end is a transcript's end. An extension never enters the exons of other "
            "genes or other UTRs, and stops where the read ends stop (--extension-gap). Its "
            "sites are longer than the annotated UTR, and marked in the var column "
            "`in_extension`. 0 (the default): the annotated UTRs only."
        ),
    ),
]
ExtensionGap = Annotated[
    int | str | None,
    Parameter(
        group=INPUTS,
        converter=extension_gap,
        show_default=False,
        help=(
            "Where the UTR extensions stop: at the first stretch of more than this many nt "
            "without read ends, from the annotated end outwards, over all the input files. "
            "Default 20. none: count every read end within --extend-utrs."
        ),
    ),
]

IncludeNoncoding = Annotated[
    bool,
    Parameter(
        group=INPUTS,
        negative="",
        show_default=False,
        help=(
            "Count the ends of non-coding genes too, which have no UTRs: the first exon of "
            "each non-coding transcript for 5' protocols, its last for 3' protocols, as if it "
            "were a UTR (var `noncoding`). Of the biotypes of --noncoding-biotypes; exons that "
            "overlap a coding gene's are left out. Off by default."
        ),
    ),
]
NoncodingBiotypes = Annotated[
    list[str] | None,
    Parameter(
        group=INPUTS,
        consume_multiple=True,
        show_default=False,
        help=(
            "The transcript biotypes of --include-noncoding, as the GTF names them "
            "(transcript_biotype or transcript_type). Default: lncRNA."
        ),
    ),
]

ProtocolPlatform = Annotated[
    str,
    Parameter(
        name=("--protocol-platform", "-p"),
        group=PROTOCOL,
        help=(
            "Sequencing protocol: 10x, smartseq, smart-seq_cap, smart-seq_cap-readname, "
            "5prime10x, standard_10x (Cell Ranger BAM), standard_smartseq, truseq "
            "(stranded bulk RNA-seq, e.g. TruSeq Stranded mRNA), bulk_pe (unstranded "
            "paired-end bulk RNA-seq; one observation per fragment, at the fragment's "
            "polyA-distal base) or bulk_5prime (paired-end bulk 5' libraries, read 1 "
            "starting at the RNA's 5' end, the UMI at the end of the read name)."
        ),
    ),
]
ProtocolVersion = Annotated[
    int,
    Parameter(
        name=("--protocol-version", "-v"),
        group=PROTOCOL,
        help="Version of the protocol used in library preparation.",
    ),
]
Strandedness = Annotated[
    Literal["reverse", "forward", "unstranded"] | None,
    Parameter(
        group=PROTOCOL,
        help=(
            "Library strandedness, for stranded bulk protocols such as truseq: reverse "
            "(the default for truseq, right for TruSeq Stranded mRNA), forward or "
            "unstranded. Protocols with a fixed strand convention ignore it."
        ),
    ),
]
UmiLength = Annotated[
    int | str | None,
    Parameter(
        converter=umi_length,
        metavar="N|any",
        group=PROTOCOL,
        help=(
            "Length of the UMIs in nt, or any, for the protocols that read them from the "
            "read name or after a tag: smart-seq_cap and smart-seq_cap-readname (8 by "
            "default) and bulk_5prime (any by default). Reads whose UMI has another "
            "length are skipped, and counted as no_umi in the mapping summary."
        ),
    ),
]
DedupStrategy = Annotated[
    Literal["keep_first", "keep_max", "position"] | None,
    Parameter(
        group=PROTOCOL,
        help=(
            "How to remove the duplicates of a molecule, for the protocols with UMIs: "
            "keep_first keeps the first read of each cell (or sample) and UMI in a UTR; "
            "keep_max, the one that reaches furthest into the UTR; position, one read per "
            "cell, UMI and position, so that molecules that got the same UMI by chance "
            "count apart. Bulk libraries need position: a sample's UTR can hold more "
            "molecules than there are UMIs. The default depends on the protocol "
            "(position for bulk_5prime)."
        ),
    ),
]
UmiErrorCorrection = Annotated[
    bool,
    Parameter(
        group=PROTOCOL,
        negative="",
        show_default=False,
        help=(
            "Remove UMI errors: distinct UMIs that a PCR or sequencing error made one base "
            "away from a UMI of the same 5' end. For bulk 5' libraries, with --dedup-strategy "
            "position (the default of bulk_5prime) and a fixed --umi-length; fitted per BAM "
            "file. Off by default."
        ),
    ),
]
# `str` makes the option take a value, as in `-L True`: a plain bool is a flag.
LabelBatches = Annotated[
    bool | str | None,
    Parameter(
        name=("--label-batches", "-L"),
        converter=truth_value,
        metavar="TRUE|FALSE",
        group=PROTOCOL,
        help=(
            "Whether to label each barcode or sample with its batch from the annotation "
            "file, so recycled barcodes or repeated sample IDs stay apart. The default "
            "depends on the protocol."
        ),
    ),
]
BatchMergeMethod = Annotated[
    Literal["union", "intersection"] | None,
    Parameter(
        name=("--batch-merge-method", "-m"),
        group=PROTOCOL,
        help=(
            "How to combine samples or batches that cover different UTRs: union keeps "
            "every UTR, intersection only the UTRs that all of them cover. The default "
            "depends on the protocol."
        ),
    ),
]

SummarizationLevel = Annotated[
    Literal["utr", "gene"],
    Parameter(
        name=("--summarization-level", "-s"),
        converter=lowercase_choice,
        group=PEAK_CALLING,
        help="Count sites per (merged) UTR, or per gene, joining the UTRs of each gene.",
    ),
]
RawSizes = Annotated[
    bool,
    Parameter(
        name=("--raw-sizes", "-r"),
        group=PEAK_CALLING,
        show_default=False,
        help=(
            "Count each molecule at its own UTR size instead of collapsing the sizes "
            "into peaks. The KDE peaks then go to a second file, `<out>_kde.h5ad`."
        ),
    ),
]
# The help of the bandwidth options: what a rule is.
BANDWIDTH_RULES_HELP = (
    "A rule sets a bandwidth per UTR from the spread of its sizes, narrower as its "
    "molecules grow in number: scott (SD x n^-1/5) or silverman (0.9 x min(SD, "
    "IQR/1.34) x n^-1/5, which several sites in a UTR inflate less), scaled as in "
    "scott:0.5."
)
# The help of the options that -b optimize needs.
OPTIMIZE_HELP = (
    "Or optimize: score the --candidates with each --kde-kernel by the sites that look "
    "true (the polyadenylation signal 10-30 nt before 3' sites, the initiator at 5' "
    "sites, or the --known-sites; see --score and qc score-bandwidths), and call the "
    "peaks with the best. Their scores go to <out>_bandwidth_scores.tsv."
)
KdeBandwidth = Annotated[
    Bandwidth,
    Parameter(
        name=("--kde-bandwidth", "-b"),
        converter=bandwidth_or_optimize,
        metavar="NT|RULE|optimize",
        group=PEAK_CALLING,
        help=(
            "Bandwidth of the KDE that collapses UTR sizes into peaks: a number of nt, "
            "or a rule. With the Gaussian kernel, each molecule spreads into a bell "
            "curve whose standard deviation is the bandwidth: with 12, two equally used "
            "sites stay apart only from 25 nt on, and less equal ones from further. 12 "
            "suits 3'-end-enriched assays, where reads pile up within a "
            "few bp of the polyadenylation site. Randomly fragmented libraries spread "
            "more per site and need a wider kernel, or the spread splits into many close "
            "pseudo-peaks. For 5' data, 12 joins start sites a few nt apart: try "
            f"--kde-kernel linear with -b optimize. {BANDWIDTH_RULES_HELP} {OPTIMIZE_HELP}"
        ),
    ),
]
# The help of the kernel options: what the kernels do.
KERNELS_HELP = (
    "The Gaussian smooths the most and suits 3' data. The linear kernel keeps the peaks "
    "on the sizes where the molecules are, as transcription start sites need (5' data). "
    "For all kernels but the Gaussian and the exponential, the bandwidth is the "
    "kernel's half-width."
)
# No help panel: the commands add theirs.
KdeKernel = Annotated[
    Kernel,
    Parameter(converter=lowercase_choice, help=f"Kernel of the KDE. {KERNELS_HELP}"),
]
KdeKernels = Annotated[
    tuple[Kernel, ...],
    Parameter(
        name="--kde-kernel",
        consume_multiple=1,
        converter=kernels,
        show_default=lambda kernels: " ".join(kernels),
        help=(
            f"Kernel of the KDE. {KERNELS_HELP} With -b optimize, give several to choose "
            "among them too, as in --kde-kernel gaussian linear."
        ),
    ),
]
# No help panel: the commands add theirs.
PeakCaller = Annotated[
    str,
    Parameter(
        converter=peak_caller,
        metavar="NAME",
        help=(
            "Method that collapses each UTR's sizes into sites: kde (the kernel density "
            "estimate of --kde-kernel and the bandwidth), or one that a plugin adds "
            "(see docs/extending.md)."
        ),
    ),
]

Out = Annotated[
    str,
    Parameter(
        name=("--out", "-o"),
        group=OUTPUT,
        help="File to write the count matrix to (.h5ad). The log file goes next to it.",
    ),
]
StoreIntermediate = Annotated[
    bool,
    Parameter(
        name=("--store-intermediate", "-i"),
        group=OUTPUT,
        show_default=False,
        help=(
            "Also store the intermediate files (UTR reference, read mappings) in "
            "./intermediate/, from which `count` can redo the last steps quickly."
        ),
    ),
]
LogLevel = Annotated[
    Literal["debug", "info", "warning", "error"],
    Parameter(
        name=("--log-level", "-l"),
        converter=lowercase_choice,
        group=OUTPUT,
        help="Level of the messages to show.",
    ),
]
NoLogFile = Annotated[
    bool,
    Parameter(group=OUTPUT, show_default=False, help="Don't write a log file."),
]
# No help panel: the pipeline commands add theirs, `Annotated[Cores, Parameter(group=OUTPUT)]`.
Cores = Annotated[
    int | None,
    Parameter(
        help=(
            "Maximum number of worker processes. By default, and for 0 or less, all "
            "cores but one. Inside Snakemake, pass the rule's {threads}."
        ),
    ),
]

# Options of the commands that process count matrices, which have no help panels.
UtrNameColumn = Annotated[
    str,
    Parameter(
        name=("--utr-name-column", "-u"),
        help="Column of the count matrix's .var table with the UTR names.",
    ),
]
# The help of the options of bandwidths to score: their defaults.
CANDIDATES_HELP = (
    f"By default, for 3' data {' '.join(map(str, CANDIDATE_BANDWIDTHS['three_prime']))}; "
    f"for 5' data {' '.join(map(str, CANDIDATE_BANDWIDTHS['five_prime']))}. In bash, "
    "{2..20..2} gives 2 4 ... 20."
)
CandidateBandwidths = Annotated[
    tuple[Bandwidth, ...] | None,
    Parameter(
        consume_multiple=1,
        converter=candidate_bandwidths,
        metavar="NT|RULE",
        show_default=False,
        help=(
            "The bandwidths that -b optimize chooses from: numbers of nt, or rules. "
            f"{CANDIDATES_HELP}"
        ),
    ),
]
ScoredBandwidths = Annotated[
    tuple[Bandwidth, ...] | None,
    Parameter(
        name=("--bandwidths", "-b"),
        consume_multiple=1,
        converter=bandwidths,
        metavar="NT|RULE",
        show_default=False,
        help=(
            "The bandwidths to score: numbers of nt, or rules; 0 scores the raw sizes. "
            f"{CANDIDATES_HELP}"
        ),
    ),
]
Bandwidths = Annotated[
    tuple[Bandwidth, ...],
    Parameter(
        name=("--bandwidths", "-b"),
        consume_multiple=1,
        converter=bandwidths_or_optimize,
        metavar="NT|RULE|optimize",
        show_default=lambda bandwidths: " ".join(map(str, bandwidths)),
        help=(
            "One or more bandwidths of the KDE: numbers of nt, or rules. "
            f"{BANDWIDTH_RULES_HELP} {OPTIMIZE_HELP}"
        ),
    ),
]
# The help of the score options: the scores.
SCORES_HELP = (
    "pas (the default for 3' data): molecules at sites 10-30 nt after a "
    "polyadenylation signal, AATAAA. initiator (the default for "
    "5' data): molecules at sites with C or T at -1 and A or G at +1, where RNA "
    "polymerase II starts. known-sites: molecules at sites near the --known-sites, "
    "which rewards smoothing up to the width of the database's clusters. pas and "
    "initiator read the --genome."
)
# No help panel: the commands add theirs.
Scores = Annotated[
    tuple[str, ...] | None,
    Parameter(
        name="--score",
        consume_multiple=1,
        converter=scores,
        metavar="NAME",
        show_default=False,
        help=(
            "How -b optimize scores the candidates, by the sites that look true: "
            f"{SCORES_HELP} With several, the first chooses."
        ),
    ),
]
# No help panel: the pipeline commands add theirs.
Genome = Annotated[
    str | None,
    Parameter(
        help=(
            "Genome sequence (FASTA) of the annotation, for -b optimize with the pas or "
            "initiator score; chromosomes match with or without chr."
        ),
    ),
]
# No help panel: the commands add theirs.
KnownSites = Annotated[
    str | None,
    Parameter(
        help=(
            "Known sites (BED, plain or gzipped) of the annotation's genome assembly, for "
            "the known-sites score: polyadenylation sites such as PolyASite's for 3' "
            "data, transcription start sites such as refTSS's for 5' data."
        ),
    ),
]
