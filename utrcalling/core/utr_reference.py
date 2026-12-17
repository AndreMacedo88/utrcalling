"""The UTRs of a GTF annotation, merged into the UTR reference that reads are mapped to.

Reads GTF files and merges overlapping regions with pandas, exactly as
utrcalling did with gtfparse and BEDTools (``bedtools merge -s``) before
version 5.1.0: the same UTRs, names and columns.
"""

from __future__ import annotations

import heapq
import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from utrcalling.core import inputs
from utrcalling.core.errors import InputError, listed
from utrcalling.core.module_log import module_logger

# The columns of a GTF file before its attributes.
GTF_COLUMNS = ["seqname", "source", "feature", "start", "end", "score", "strand", "frame"]
# The attributes of each UTR that the reference keeps.
UTR_ATTRIBUTES = ("gene_id", "transcript_id", "gene_name")
# The columns of a merged region, as BED files name them (see merge_regions).
BED_COLUMNS = ["chrom", "start", "end", "name", "score", "strand", "thickStart", "thickEnd"]
# An exon's gene, as read_exons reads it: the value of gene_id, quoted or not.
_GENE_ID = re.compile(r'(?:^|;)\s*gene_id "?([^";]*)"?')
_TRANSCRIPT_ID = re.compile(r'(?:^|;)\s*transcript_id "?([^";]*)"?')
_TRANSCRIPT_BIOTYPE = re.compile(r'(?:^|;)\s*transcript_(?:biotype|type) "?([^";]*)"?')
_GENE_NAME = re.compile(r'(?:^|;)\s*gene_name "?([^";]*)"?')


def read_gtf(gtf_file: str, feature: str | None = None) -> pd.DataFrame:
    """The rows of a GTF file, with each attribute as a column, as gtfparse 1.x read them.

    Args:
        gtf_file: Path to a GTF annotation file (plain or gzipped).
        feature: Only the rows of this feature type, such as ``three_prime_utr``:
            much faster on whole-genome annotations, whose other lines are
            skipped unread.

    Returns:
        A row per feature, with the GTF columns (``seqname``, ``source``,
        ``feature``, ``start`` and ``end`` (1-based, inclusive), ``score``
        (float32), ``strand`` and ``frame`` (0 for ".")), then a column per
        attribute in the order they first appear, as text: "" for rows
        without it, the values of an attribute given twice joined by ",".
    """
    logger = module_logger()
    logger.info("Reading the GTF file")
    with inputs.open_text(gtf_file, "GTF file") as gtf:
        if feature is None:
            text = gtf.read()
        else:
            marker = f"\t{feature}\t"
            text = "".join(line for line in gtf if marker in line)
    try:
        table = pd.read_csv(
            io.StringIO(text),
            sep="\t",
            comment="#",
            names=[*GTF_COLUMNS, "attribute"],
            skipinitialspace=True,
            skip_blank_lines=True,
            dtype={"start": np.int64, "end": np.int64, "score": np.float32, "seqname": str},
            na_values=".",
            converters={"frame": lambda frame: 0 if frame == "." else int(frame)},
        )
    except ValueError as error:  # pandas' ParserError too
        raise InputError(
            f"{gtf_file} is not a GTF file: {malformed_row(gtf_file, feature)}"
        ) from error
    for column in ("seqname", "source", "strand", "frame"):
        table[column] = [str(value) for value in table[column]]
    if feature is not None:
        table = table[table["feature"] == feature].reset_index(drop=True)
    attributes = _expand_attributes(table["attribute"])
    table = table.drop(columns="attribute")
    for name, values in attributes.items():
        table[name] = values
    logger.info("Finished reading the GTF file")
    return table


class MissingFeatureError(InputError):
    """A GTF without rows of the UTR feature asked for."""


def malformed_row(gtf_file: str | Path, feature: str | None = None) -> str:
    """What is wrong with the first row of a GTF file that is not a GTF row.

    Args:
        gtf_file: Path to the GTF file (plain or gzipped).
        feature: Only look at the rows of this feature, as read_gtf reads them.

    Returns:
        A sentence, as in "line 4 has 12 tab-separated columns, not 9.".
    """
    marker = None if feature is None else f"\t{feature}\t"
    with inputs.open_text(gtf_file, "GTF file") as gtf:
        for number, line in enumerate(gtf, start=1):
            if line.startswith("#") or not line.strip() or (marker and marker not in line):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != len(GTF_COLUMNS) + 1:
                return f"line {number} has {len(fields)} tab-separated columns, not 9."
            start, end, score = fields[3], fields[4], fields[5]
            if not (start.isdigit() and end.isdigit()):
                return f"line {number} has start {start!r} and end {end!r}, not whole numbers."
            if score not in (".", "") and not _is_number(score):
                return f"line {number} has score {score!r}, not a number or '.'."
    return "its rows do not have the 9 tab-separated columns of GTF rows."


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def looks_like_gff3(gtf_file: str | Path) -> bool:
    """Whether a file given as a GTF file is a GFF3 file, whose attributes are key=value."""
    with inputs.open_text(gtf_file, "GTF file") as gtf:
        for line in gtf:
            if line.startswith("##gff-version 3"):
                return True
            if line.startswith("#") or not line.strip():
                continue
            attributes = line.rstrip("\n").split("\t")[-1]
            return "=" in attributes.split(";")[0] and '"' not in attributes
    return False


# What to do with a GFF3 file given as the GTF file.
GFF3_ADVICE = (
    "is a GFF3 file, whose attributes are written key=value: utrcalling reads GTF files "
    '(gene_id "value";). Give the GTF file of the same annotation release, or convert this '
    "one, as with gffread -T"
)


# The codon that tells each end-specific feature's part of generic UTR rows.
_CLASSIFIED_ENDS = {"three_prime_utr": ("3'", "stop"), "five_prime_utr": ("5'", "start")}
# How many feature types a missing-feature message lists.
_LISTED_TYPES = 20


def feature_types(gtf_file: str | Path) -> Counter[str]:
    """Count the rows of each feature type (column 3) of a GTF file."""
    with inputs.open_text(gtf_file, "GTF file") as gtf:
        return Counter(
            fields[2]
            for fields in (line.split("\t", 8) for line in gtf if not line.startswith("#"))
            if len(fields) == 9
        )


def missing_feature_message(gtf_file: str | Path, feature: str, utr_end: str | None) -> str:
    """Explain why a GTF gave no UTR rows, and which --feature would give some.

    Args:
        gtf_file: Path to the GTF annotation file (plain or gzipped).
        feature: The feature asked for, such as ``three_prime_utr`` or ``UTR``.
        utr_end: The end whose generic ``UTR`` rows were classified too, or
            None if only *feature* was read.

    Returns:
        The message, naming the feature types the GTF has. GENCODE and Cell
        Ranger GTFs, whose UTRs are generic ``UTR`` rows, get the --feature
        that classifies them; Ensembl GTFs given ``-f UTR`` get theirs.
    """
    types = feature_types(gtf_file)
    if not types:
        return f"{gtf_file} is not a GTF file: it has no rows of 9 tab-separated columns."
    if looks_like_gff3(gtf_file):
        return f"{gtf_file} {GFF3_ADVICE}."
    # Generic rows are classified in any case, explicit ones read as spelled.
    present = {kind.casefold() for kind in types}
    if utr_end is not None and feature.casefold() == "utr" and f"{utr_end}_utr" in types:
        return (
            f"{gtf_file} has no generic UTR rows to classify, but it has {utr_end}_utr rows "
            f"(Ensembl style). Leave out -f/--feature, or use -f {utr_end}_utr."
        )
    if utr_end is None and feature in _CLASSIFIED_ENDS and "utr" in present:
        end, codon = _CLASSIFIED_ENDS[feature]
        return (
            f"{gtf_file} has no {feature} rows: like GENCODE and Cell Ranger GTFs, it marks "
            "the UTRs of both ends as UTR. Leave out -f/--feature, or use -f UTR: utrcalling "
            f"then takes the {end} UTRs from these rows, by each transcript's CDS and {codon} codon."
        )
    if utr_end is not None and feature.casefold() != "utr":
        feature = f"{feature} or generic UTR"
    kinds = sorted(types, key=str.casefold)
    names = listed(kinds, shown=_LISTED_TYPES)
    return (
        f"{gtf_file} has no {feature} rows. Its feature types (column 3) are: {names}. "
        "Check -f/--feature, and that this is the GTF you meant."
    )


def read_exons(gtf_file: str, transcripts: bool = False) -> pd.DataFrame:
    """The exons of a GTF file, with only what UTR extensions need: much lighter than read_gtf.

    Args:
        gtf_file: Path to a GTF annotation file (plain or gzipped).
        transcripts: Whether to read each exon's transcript too, for the
            exons of non-coding genes (see :func:`noncoding_ends`).

    Returns:
        A row per exon, with ``seqname``, ``start`` and ``end`` (1-based,
        inclusive), ``strand`` and ``gene_id``; with *transcripts*, also
        ``transcript_id``, ``biotype`` (``transcript_biotype``, as Ensembl
        names it, or ``transcript_type``, as GENCODE does) and ``gene_name``.
        Missing attributes are "".
    """
    columns: dict[str, list[str]] = {name: [] for name in ("seqname", "start", "end", "strand")}
    attributes = {"gene_id": _GENE_ID}
    if transcripts:
        attributes |= {
            "transcript_id": _TRANSCRIPT_ID,
            "biotype": _TRANSCRIPT_BIOTYPE,
            "gene_name": _GENE_NAME,
        }
    columns |= {name: [] for name in attributes}
    with inputs.open_text(gtf_file, "GTF file") as gtf:
        for line in gtf:
            if "\texon\t" not in line or line.startswith("#"):
                continue
            fields = line.split("\t", 8)
            if fields[2] != "exon":
                continue
            if len(fields) != len(GTF_COLUMNS) + 1 or not (
                fields[3].isdigit() and fields[4].isdigit()
            ):
                raise InputError(f"{gtf_file} is not a GTF file: {malformed_row(gtf_file, 'exon')}")
            for name, field in zip(
                ("seqname", "start", "end", "strand"), (0, 3, 4, 6), strict=True
            ):
                columns[name].append(fields[field])
            for name, pattern in attributes.items():
                value = pattern.search(fields[8])
                columns[name].append(value.group(1) if value else "")
    exons = pd.DataFrame(columns)
    exons["start"] = exons["start"].astype(np.int64)
    exons["end"] = exons["end"].astype(np.int64)
    return exons


# The transcript biotypes whose end exons --include-noncoding adds by default.
DEFAULT_NONCODING_BIOTYPES = ("lncRNA",)
# The ends of the UTRs that protocols' reads mark (Protocol.utr_end).
UTR_ENDS = ("three_prime", "five_prime")


@dataclass(frozen=True)
class Noncoding:
    """Which non-coding transcripts add their end exons to the UTRs (see :func:`noncoding_ends`).

    Attributes:
        utr_end: The end of the transcripts that the protocol's reads mark
            (Protocol.utr_end): ``five_prime`` takes their first exons,
            ``three_prime`` their last.
        biotypes: The transcript biotypes to take.
    """

    utr_end: str
    biotypes: tuple[str, ...] = DEFAULT_NONCODING_BIOTYPES

    def __post_init__(self) -> None:
        if self.utr_end not in UTR_ENDS:
            raise ValueError(f"utr_end {self.utr_end!r}: expected three_prime or five_prime")
        if len(self.biotypes) == 0:
            raise ValueError("Non-coding transcripts: give at least one biotype")

    def settings(self) -> dict[str, list[str] | str]:
        """The settings that the reference carries to `count`, and the provenance records."""
        return {"noncoding_biotypes": list(self.biotypes), "utr_end": self.utr_end}


def noncoding_ends(exons: pd.DataFrame, utrs: pd.DataFrame, noncoding: Noncoding) -> pd.DataFrame:
    """The end exons of non-coding transcripts, as UTR features of the reference.

    Non-coding genes have no UTRs, so utrcalling cannot see the ends of their
    transcripts. This takes the exon that holds the end the protocol's reads
    mark: the first exon of each transcript for 5' protocols, its last for 3'
    protocols, as 5'UTRs and 3'UTRs hold them for coding transcripts. Only the
    transcripts of *noncoding.biotypes*, of genes without UTR features in
    *utrs*, and only exons that overlap no exon of a gene with UTR features on
    their strand: the UTRs of coding genes stay as they are.

    Args:
        exons: The exons of the annotation, with transcripts (see
            :func:`read_exons`).
        utrs: The UTR features of the annotation.
        noncoding: Which transcripts, and which end.

    Returns:
        A row per end exon, with the columns of the UTR features that the
        reference keeps: seqname, start, end, gene_id, score (NaN), strand,
        transcript_id and gene_name.
    """
    coding_genes = set(utrs["gene_id"].astype(str))
    chosen = exons[
        exons["biotype"].isin(noncoding.biotypes)
        & ~exons["gene_id"].isin(coding_genes)
        & (exons["transcript_id"] != "")
        & exons["strand"].isin(["+", "-"])
    ]
    if len(chosen) == 0:
        module_logger().warning(
            "No transcripts of the biotypes %s in the annotation, outside genes with UTRs "
            "(utrcalling reads transcript_biotype or transcript_type).",
            ", ".join(noncoding.biotypes),
        )
    # The first exon (5') or the last (3'), in the transcript's direction.
    lower = (chosen["strand"] == "+") == (noncoding.utr_end == "five_prime")
    order = np.where(lower, chosen["start"], -chosen["end"])
    ends = (
        chosen.assign(order=order)
        .sort_values(["transcript_id", "order"], kind="stable")
        .drop_duplicates("transcript_id")
    )
    coding_exons = exons[exons["gene_id"].isin(coding_genes)]
    ends = ends[~_overlaps(ends, coding_exons)]
    return pd.DataFrame(
        {
            "seqname": ends["seqname"].to_numpy(),
            "start": ends["start"].to_numpy(np.int64),
            "end": ends["end"].to_numpy(np.int64),
            "gene_id": ends["gene_id"].to_numpy(),
            "score": np.full(len(ends), np.nan, dtype=np.float32),
            "strand": ends["strand"].to_numpy(),
            "transcript_id": ends["transcript_id"].to_numpy(),
            "gene_name": ends["gene_name"].to_numpy(),
        }
    )


def _overlaps(regions: pd.DataFrame, others: pd.DataFrame) -> npt.NDArray[np.bool_]:
    """Whether each region overlaps one of *others* on its chromosome and strand."""
    found = np.zeros(len(regions), dtype=bool)
    groups = others.groupby(["seqname", "strand"], sort=False).indices
    for key, rows in regions.groupby(["seqname", "strand"], sort=False).indices.items():
        if key not in groups:
            continue
        group = others.iloc[groups[key]].sort_values("start", kind="stable")
        starts = group["start"].to_numpy()
        highest_end = np.maximum.accumulate(group["end"].to_numpy())
        # The last exon starting at or before each region's end reaches its start?
        last = np.searchsorted(starts, regions["end"].to_numpy()[rows], side="right") - 1
        reach = np.where(last >= 0, highest_end[np.maximum(last, 0)], -1)
        found[rows] = reach >= regions["start"].to_numpy()[rows]
    return found


def _expand_attributes(attribute_strings: pd.Series) -> dict[str, list[str]]:
    """Each attribute's values, from GTF attribute strings such as 'gene_id "G1"; gene_name "A";'.

    As gtfparse 1.x expands them: fields split at ";", a field's name and value
    are its first two words, quotes around the value are dropped, a missing
    attribute is "", and an attribute given twice in a row has its values
    joined by ",". (gtfparse also repairs ';"' and ';-' inside values, from
    some Ensembl releases.)
    """
    columns: dict[str, list[str]] = {}
    count = len(attribute_strings)
    for row, text in enumerate(attribute_strings):
        text = text.replace(';"', '"').replace(";-", "-")
        for field in text.split(";"):
            parts = field.strip().split(" ", 2)[:2]
            if len(parts) != 2:
                continue
            name, value = parts
            if value.startswith('"'):
                value = value.replace('"', "")
            if name not in columns:
                columns[name] = [""] * count
            column = columns[name]
            column[row] = value if column[row] == "" else f"{column[row]},{value}"
    return columns


def open_gtf(gtf_file: str) -> pd.DataFrame:
    """Parse a GTF annotation file to a pandas DataFrame (see :func:`read_gtf`).

    Args:
        gtf_file: Path to a GTF annotation file (plain or gzipped).

    Returns:
        A DataFrame with all features from the GTF file.
    """
    return read_gtf(gtf_file)


def extract_feature(gtf_df: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Extract rows matching a specific feature type from a GTF DataFrame.

    Args:
        gtf_df: GTF annotation DataFrame.
        feature: Feature type to filter (e.g., 'three_prime_utr', 'five_prime_utr').

    Returns:
        A filtered DataFrame containing only rows with the specified feature.
    """
    logger = module_logger()
    logger.info("Filtering GTF reference file to retrieve only the UTR annotations")

    utr_df = gtf_df[gtf_df["feature"] == feature]
    return utr_df


def prepare_annotations_index(
    annotations_extra: list[str],
) -> tuple[list[str], list[int]]:
    """Build column list and index positions for BED merge operations.

    Args:
        annotations_extra: List of additional annotation column names beyond
            the standard seqname/start/end.

    Returns:
        A (columns, indices) tuple where columns is the full column list and
        indices are 1-based positions for the extra annotations.
    """
    main = ["seqname", "start", "end"]
    annotations_columns = main + annotations_extra
    annotations_index = list(range(len(main) + 1, len(annotations_columns) + 1))
    return annotations_columns, annotations_index


def merge_regions(regions: pd.DataFrame) -> pd.DataFrame:
    """Merge the overlapping regions of each strand, exactly as ``bedtools merge -s -o distinct`` does.

    A port of the merge of BEDTools 2.31 (FileRecordMergeMgr), which built
    utrcalling's UTR reference before version 5.1.0, so the reference stays
    the same. The regions are read in order, as BED records: chromosome,
    start and end (here the GTF's 1-based start, as utrcalling always wrote
    it, and its end), then annotations, the sixth being the strand. A region
    whose start equals its end counts as 1 nt wider on each side. Each merged
    region begins with the record of the lowest start among those set aside
    so far (from the other strand, or past the merged region before), or else
    with the next record; it takes the following records of its strand that
    start at or before its furthest end, so records that only touch join too.
    Records without a strand (".") are left out.

    Args:
        regions: The regions, sorted by chromosome (by name, as text) and
            start, as bedtools needs them, with chrom, start and end first, the
            strand sixth, and other annotations.

    Returns:
        A merged region per row, in the order bedtools writes them, with the
        columns of BED_COLUMNS: chromosome, the first record's start, the
        furthest end (a lone region keeps its own coordinates), then each
        annotation as the comma-separated distinct values of its records,
        sorted as text. The columns' types are those pandas reads from text,
        as utrcalling read BEDTools' output before.
    """
    module_logger().info("Merging overlapping UTR regions")
    # The values as text, as in a BED file, with "." for missing ones.
    text = regions.to_csv(sep="\t", header=False, na_rep=".", index=False)
    bed = pd.read_csv(io.StringIO(text), sep="\t", header=None, dtype=str, keep_default_na=False)
    chroms = bed[0].tolist()
    strands = bed[5].tolist()
    starts = bed[1].astype(np.int64).tolist()
    ends = bed[2].astype(np.int64).tolist()
    zero_length = [start == end for start, end in zip(starts, ends, strict=True)]
    wide_starts = [start - zero for start, zero in zip(starts, zero_length, strict=True)]
    wide_ends = [end + zero for end, zero in zip(ends, zero_length, strict=True)]
    chromosome_order: dict[str, int] = {}
    for chrom in chroms:
        chromosome_order.setdefault(chrom, len(chromosome_order))

    # Records set aside, per strand: heaps by chromosome, start and end.
    stored: dict[str, list[tuple[int, int, int, int]]] = {"+": [], "-": []}

    def store(record: int) -> None:
        if strands[record] in stored:  # records without a strand are dropped
            key = (chromosome_order[chroms[record]], wide_starts[record], wide_ends[record], record)
            heapq.heappush(stored[strands[record]], key)

    def take_stored(strand: str | None = None) -> int | None:
        """The stored record of the lowest position, of *strand* or of either."""
        heaps = [stored[strand]] if strand is not None else [stored["+"], stored["-"]]
        heaps = [heap for heap in heaps if heap]
        if not heaps:
            return None
        lowest = min(heaps, key=lambda heap: heap[0][:3])  # "+" first at equal positions
        return heapq.heappop(lowest)[3]

    unread = iter(range(len(bed)))
    groups: list[list[int]] = []
    while True:
        first = take_stored()
        while first is None:
            first = next(unread, None)
            if first is None:
                break
            if strands[first] not in stored:
                first = None
        if first is None:
            break
        group, furthest = [first], wide_ends[first]
        while True:
            record = take_stored(strands[first])
            from_storage = record is not None
            if record is None:
                record = next(unread, None)
            if record is None:
                break
            if chroms[record] != chroms[first] or wide_starts[record] > furthest:
                store(record)
                break
            if strands[record] not in stored:
                continue
            if not from_storage and strands[record] != strands[first]:
                store(record)
                continue
            group.append(record)
            furthest = max(furthest, wide_ends[record])
        groups.append(group)

    annotations = [bed[column].tolist() for column in range(3, bed.shape[1])]
    rows = []
    for group in groups:
        first = group[0]
        if len(group) == 1:
            row = [chroms[first], starts[first], ends[first]]
        else:
            row = [chroms[first], wide_starts[first], max(wide_ends[record] for record in group)]
        for values in annotations:
            row.append(",".join(sorted({values[record] for record in group})))
        rows.append(row)
    text = pd.DataFrame(rows).to_csv(sep="\t", header=False, index=False)
    return pd.read_csv(io.StringIO(text), sep="\t", names=BED_COLUMNS[: bed.shape[1]])


def generate_utr_name(utr_df: pd.DataFrame) -> pd.DataFrame:
    """Generate unique UTR names by appending occurrence counts.

    For UTRs with the same gene-level name, appends '_2', '_3', etc.
    to distinguish them. Sets 'utr_name' as the DataFrame index.

    Uses vectorized groupby+cumcount instead of row-by-row iteration.

    Args:
        utr_df: A UTR DataFrame with a 'name' column.

    Returns:
        The DataFrame with a new 'utr_name' index column.

    Raises:
        TypeError: If input is not a DataFrame.
    """
    if not isinstance(utr_df, pd.DataFrame):
        raise TypeError(f"Please turn your {type(utr_df)} object to a pandas DataFrame")
    # sort by name so that name incrementation is handled correctly later on.
    utr_df = utr_df.sort_values(by=["chrom", "start", "end"])

    # Vectorized: compute occurrence number within each name group
    occurrence = utr_df.groupby("name", sort=False).cumcount()
    # First occurrence (0) gets no suffix; subsequent ones get _2, _3, ...
    suffix = occurrence.map(lambda x: f"_{x + 1}" if x > 0 else "")
    utr_df["utr_name"] = utr_df["name"].astype(str) + suffix

    utr_df = utr_df.set_index("utr_name")
    return utr_df


def correct_column_names(utr_df: pd.DataFrame) -> pd.DataFrame:
    """Rename BED thickStart/thickEnd columns to transcript_id/gene_name.

    Args:
        utr_df: A UTR DataFrame from BED parsing.

    Returns:
        The DataFrame with renamed columns.
    """
    utr_df = utr_df.rename(columns={"thickStart": "transcript_id", "thickEnd": "gene_name"})
    return utr_df


def subset_reference_data(
    utr_sizes: pd.DataFrame, utr_reference_regions: pd.DataFrame
) -> pd.DataFrame:
    """Subset the UTR reference to only UTRs present in the read data.

    Args:
        utr_sizes: Flat DataFrame with a 'utr_name' column.
        utr_reference_regions: Full UTR reference DataFrame indexed by utr_name.

    Returns:
        A deduplicated subset of the reference containing only matching UTRs.
    """
    logger = module_logger()
    logger.info("Subsetting UTR reference data")

    utr_names = utr_sizes["utr_name"].unique()
    sub_utr_reference = utr_reference_regions[utr_reference_regions.index.isin(utr_names)]
    sub_utr_reference_unique = sub_utr_reference.drop_duplicates()

    return sub_utr_reference_unique
