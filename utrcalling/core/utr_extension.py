"""UTR regions that reach past their annotated distal ends (``--extend-utrs``).

Annotations often put a transcript's ends a few nt, or more, inside the real
ones. The 5' ends of reads upstream of an annotated 5'UTR, or the 3' ends of
reads downstream of an annotated 3'UTR, then fall outside every UTR region,
and are lost. With an extension, each UTR region whose distal end is the end
of a transcript (its 5' end for 5' protocols, its 3' end for 3' protocols)
reaches up to *length* nt further. Its proximal end stays where it is, so UTR
sizes keep their meaning: a site in the extension has a size longer than the
annotated UTR.

An extension stops before:

- an exon of another gene, on the region's strand, or on either strand when
  the protocol counts the reads of both;
- another UTR region of the reference (of any gene), so that regions never
  merge and the annotated ones keep their coordinates;
- the chromosome's ends.

Two extensions that grow
towards each other on opposite strands, for protocols that count both, share
the room between them, half each, so that no read counts in both. The exons
of the region's own genes do not stop it: a non-coding isoform that
starts further upstream (5') or ends further downstream (3') shows that the
gene is transcribed there.

Within that room, an extension reaches as far as the read ends continue the
UTR's end (:func:`stop_at_ends`): from the annotated end outwards, as long as
the next position with read ends, pooled over all the inputs, is at most *gap*
nt away. So it takes in the sites that the annotation cuts through or just
misses, and stops before the scattered ends further out. With no gap, it
counts every read end in the room.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from utrcalling.core.errors import InputError, listed
from utrcalling.core.module_log import module_logger

UTR_ENDS = ("three_prime", "five_prime")
# By default, consecutive supporting ends can be at most 20 nt apart,
# the gap of distance clustering of 5' ends (CAGEr's "distclu").
DEFAULT_GAP = 20
# The extension gap that counts every read end within the extension.
NO_GAP = "none"
# The column of read mappings with each molecule's size from its reads inside
# the annotated UTR alone (-1 if none), for protocols that keep one molecule per
# UMI and UTR (keep_first, keep_max; see utr_mapping._process_interval_batch):
# what a molecule falls back on when the size from all its reads lies past
# where its UTR's extension stops.
ANNOTATED_SIZE = "utr_size_annotated"
CANDIDATES = "alternative_sizes"
FIRST_ALIGNED = "first_aligned"
CLIPPED = "clipped"
FRAGMENT_OPTIONS = "proximal_fragment_blocks"


@dataclass(frozen=True)
class Extension:
    """How far the UTR regions reach past their annotated distal ends.

    Attributes:
        length: The most nt added to a UTR region.
        utr_end: The end of the UTR that the protocol's reads mark
            (Protocol.utr_end): ``three_prime`` extends the UTRs' 3' ends,
            ``five_prime`` their 5' ends.
        both_strands: Whether the protocol counts the reads of both strands:
            then the exons of other genes on either strand stop an extension.
        chromosome_lengths: The chromosomes' lengths, from a BAM header, so
            that no extension runs past a chromosome's end.
        gap: Where the extensions stop: at the first stretch of more than
            *gap* nt without read ends (see :func:`stop_at_ends`); None to
            count every read end within *length*.
    """

    length: int
    utr_end: str
    both_strands: bool = False
    chromosome_lengths: Mapping[str, int] = field(default_factory=dict)
    gap: int | None = DEFAULT_GAP

    def __post_init__(self) -> None:
        if self.length < 1:
            raise ValueError(f"UTR extension of {self.length} nt: give 1 nt or more")
        if self.utr_end not in UTR_ENDS:
            raise ValueError(f"utr_end {self.utr_end!r}: expected three_prime or five_prime")
        if self.gap is not None and self.gap < 1:
            raise ValueError(f"extension gap of {self.gap} nt: give 1 nt or more, or none")

    def settings(self) -> dict[str, int | str]:
        """The settings that the reference carries to `count`, and the provenance records."""
        return {
            "extend_utrs": self.length,
            "extension_gap": NO_GAP if self.gap is None else self.gap,
            "utr_end": self.utr_end,
        }


def chromosome_lengths(bam: str) -> dict[str, int]:
    """The length of each chromosome in a BAM file's header."""
    import pysam

    with pysam.AlignmentFile(bam, "rb") as alignments:
        return dict(zip(alignments.references, alignments.lengths, strict=True))


def extend_regions(
    regions: pd.DataFrame, utrs: pd.DataFrame, exons: pd.DataFrame, extension: Extension
) -> pd.DataFrame:
    """Extend each UTR region whose distal end is a transcript's end (see the module).

    Args:
        regions: The merged UTR reference (see core.prepare_utr_reference_regions),
            indexed by UTR name, with chrom, start and end (1-based, inclusive),
            name (the gene IDs, joined by ",") and strand.
        utrs: The UTR features the regions were merged from, with seqname,
            start, end, strand and transcript_id.
        exons: The exons of the annotation, with seqname, start, end, strand
            and gene_id.
        extension: How far, at which end, and what stops an extension.

    Returns:
        A copy of *regions* with the extended coordinates and an ``extension``
        column: how many nt were added at the distal end (0 for regions that
        end inside a transcript, or that something stops at once).
    """
    regions = regions.copy()
    chroms = regions["chrom"].astype(str).to_numpy()
    strands = regions["strand"].astype(str).to_numpy()
    starts = regions["start"].to_numpy(dtype=np.int64)
    ends = regions["end"].to_numpy(dtype=np.int64)
    # Which way each region grows: towards lower coordinates for 5' ends on +
    # and 3' ends on -.
    lower = (strands == "+") == (extension.utr_end == "five_prime")
    distal = np.where(lower, starts, ends)
    transcript_ends = _transcript_ends(utrs, extension.utr_end)
    blockers = _Blockers(regions, exons, extension.both_strands)
    genes = regions["name"].astype(str).str.split(",").to_list()
    added = np.zeros(len(regions), dtype=np.int64)
    for row in range(len(regions)):
        if (chroms[row], strands[row], distal[row]) not in transcript_ends:
            continue  # it ends inside a transcript, at a splice site
        group = blockers.group(chroms[row], strands[row])
        own = (regions.index[row], set(genes[row]))
        if lower[row]:
            beyond = starts[row] - 1
            reach = max(beyond - extension.length + 1, 1)
            if beyond >= reach:
                stop = group.below(beyond, reach, own)
                added[row] = max(beyond - max(stop + 1, reach) + 1, 0)
        else:
            beyond = ends[row] + 1
            reach = beyond + extension.length - 1
            length = extension.chromosome_lengths.get(chroms[row])
            if length is not None:
                reach = min(reach, length)
            if beyond <= reach:
                stop = group.above(beyond, reach, own)
                added[row] = max(min(stop - 1, reach) - beyond + 1, 0)
    if extension.both_strands:
        added = _share_facing_rooms(chroms, starts, ends, lower, added)
    regions["start"] = np.where(lower, starts - added, starts)
    regions["end"] = np.where(lower, ends, ends + added)
    regions["extension"] = added
    # Sizes at the distal base of a length L region are L-1 (3') and L (5').
    regions["annotated_max_size"] = ends - starts + int(extension.utr_end == "five_prime")

    extended = added[added > 0]
    module_logger().info(
        "Extended %s of %s UTR regions past their annotated %s end, by a median of %s nt "
        "(at most %s).",
        len(extended),
        len(regions),
        "5'" if extension.utr_end == "five_prime" else "3'",
        int(np.median(extended)) if len(extended) else 0,
        extension.length,
    )
    return regions


def _share_facing_rooms(
    chroms: npt.NDArray[np.str_],
    starts: npt.NDArray[np.int64],
    ends: npt.NDArray[np.int64],
    lower: npt.NDArray[np.bool_],
    added: npt.NDArray[np.int64],
) -> npt.NDArray[np.int64]:
    """Share the room between extensions that grow towards each other, half each.

    Only regions on opposite strands grow towards each other, such as the 3'
    ends of convergent genes. Each extension stops before the next region, so a
    region growing up can only meet the first region that starts past its end.

    Args:
        chroms, starts, ends: The regions' annotated coordinates.
        lower: Whether each region grows towards lower coordinates.
        added: How far each region would grow.

    Returns:
        How far each grows, so that no position is counted by two of them.
    """
    added = added.copy()
    for chrom in np.unique(chroms):
        rows = np.flatnonzero(chroms == chrom)
        by_start = rows[np.argsort(starts[rows], kind="stable")]
        sorted_starts = starts[by_start]
        for up in rows[~lower[rows] & (added[rows] > 0)]:
            index = int(np.searchsorted(sorted_starts, ends[up], side="right"))
            if index == len(by_start):
                continue
            down = by_start[index]
            if not lower[down] or added[down] == 0:
                continue
            if ends[up] + added[up] < starts[down] - added[down]:
                continue  # they do not meet
            room = starts[down] - ends[up] - 1
            half = room // 2
            added[up] = min(added[up], max(half, 0))
            added[down] = min(added[down], max(room - half, 0))
    return added


def _transcript_ends(utrs: pd.DataFrame, utr_end: str) -> set[tuple[str, str, int]]:
    """The distal end of each transcript's UTR features: (chromosome, strand, position)."""
    utrs = utrs[(utrs["transcript_id"].astype(str) != "") & utrs["strand"].isin(["+", "-"])]
    lower = (utrs["strand"] == "+") == (utr_end == "five_prime")
    per_transcript = (
        pd.DataFrame(
            {
                "transcript": utrs["transcript_id"].astype(str).to_numpy(),
                "chrom": utrs["seqname"].astype(str).to_numpy(),
                "strand": utrs["strand"].to_numpy(),
                # The lowest start, as the negative of the highest -start.
                "distal": np.where(lower, -utrs["start"].to_numpy(), utrs["end"].to_numpy()),
                "lower": lower.to_numpy(),
            }
        )
        .groupby(["transcript", "chrom", "strand", "lower"], sort=False)["distal"]
        .max()
        .reset_index()
    )
    positions = np.where(
        per_transcript["lower"], -per_transcript["distal"], per_transcript["distal"]
    )
    return set(
        zip(
            per_transcript["chrom"],
            per_transcript["strand"],
            positions.astype(np.int64).tolist(),
            strict=True,
        )
    )


class _Blockers:
    """What stops extensions, per chromosome (and strand): other genes' exons, other regions."""

    def __init__(self, regions: pd.DataFrame, exons: pd.DataFrame, both_strands: bool) -> None:
        exons = exons[exons["strand"].isin(["+", "-"])]
        table = pd.concat(
            [
                pd.DataFrame(
                    {
                        "chrom": exons["seqname"].astype(str).to_numpy(),
                        "strand": exons["strand"].to_numpy(),
                        "start": exons["start"].to_numpy(dtype=np.int64),
                        "end": exons["end"].to_numpy(dtype=np.int64),
                        "gene": exons["gene_id"].astype(str).to_numpy(),
                        "region": "",
                    }
                ),
                pd.DataFrame(
                    {
                        "chrom": regions["chrom"].astype(str).to_numpy(),
                        "strand": regions["strand"].astype(str).to_numpy(),
                        "start": regions["start"].to_numpy(dtype=np.int64),
                        "end": regions["end"].to_numpy(dtype=np.int64),
                        "gene": "",
                        "region": regions.index.astype(str).to_numpy(),
                    }
                ),
            ],
            ignore_index=True,
        )
        self.both_strands = both_strands
        keys = ["chrom"] if both_strands else ["chrom", "strand"]
        self.groups = {
            key if isinstance(key, tuple) else (key,): _BlockerGroup(group)
            for key, group in table.groupby(keys, sort=False)
        }
        self.empty = _BlockerGroup(table.iloc[:0])

    def group(self, chrom: str, strand: str) -> _BlockerGroup:
        key = (chrom,) if self.both_strands else (chrom, strand)
        return self.groups.get(key, self.empty)


class _BlockerGroup:
    """The blockers of one chromosome (and strand), sorted by start and by end."""

    def __init__(self, table: pd.DataFrame) -> None:
        by_start = table.sort_values("start", kind="stable")
        self.start = by_start["start"].to_numpy()
        self.end_by_start = by_start["end"].to_numpy()
        # The highest end up to each blocker in start order: where to stop
        # looking for blockers that cover a position.
        self.highest_end = np.maximum.accumulate(self.end_by_start) if len(table) else self.start
        self.gene_by_start = by_start["gene"].to_numpy()
        self.region_by_start = by_start["region"].to_numpy()
        by_end = table.sort_values("end", kind="stable")
        self.end = by_end["end"].to_numpy()
        self.gene_by_end = by_end["gene"].to_numpy()
        self.region_by_end = by_end["region"].to_numpy()

    def below(self, position: int, reach: int, own: tuple[str, set[str]]) -> int:
        """The highest blocked position from *position* down to *reach* (reach - 1 if none)."""
        if self._covers(position, own):
            return position
        index = int(np.searchsorted(self.end, position, side="left")) - 1  # ends below position
        while index >= 0 and self.end[index] >= reach:
            if not _owned(self.gene_by_end[index], self.region_by_end[index], own):
                return int(self.end[index])
            index -= 1
        return reach - 1

    def above(self, position: int, reach: int, own: tuple[str, set[str]]) -> int:
        """The lowest blocked position from *position* up to *reach* (reach + 1 if none)."""
        if self._covers(position, own):
            return position
        index = int(np.searchsorted(self.start, position, side="right"))  # starts above position
        while index < len(self.start) and self.start[index] <= reach:
            if not _owned(self.gene_by_start[index], self.region_by_start[index], own):
                return int(self.start[index])
            index += 1
        return reach + 1

    def _covers(self, position: int, own: tuple[str, set[str]]) -> bool:
        """Whether a blocker that is not the region's own covers *position*."""
        index = int(np.searchsorted(self.start, position, side="right")) - 1
        while index >= 0 and self.highest_end[index] >= position:
            if self.end_by_start[index] >= position and not _owned(
                self.gene_by_start[index], self.region_by_start[index], own
            ):
                return True
            index -= 1
        return False


def _owned(gene: str, region: str, own: tuple[str, set[str]]) -> bool:
    """Whether a blocker is the region itself, or an exon of one of its genes."""
    return region == own[0] or (gene != "" and gene in own[1])


def in_extension(var: pd.DataFrame) -> npt.NDArray[np.bool_]:
    """Whether each site lies in its UTR's extension: its size is longer than the annotated UTR.

    These are the sites that would be outside the UTR without the extension.
    Sizes count from the proximal end, so the annotated UTR spans the sizes up
    to its length.

    Args:
        var: Sites with ``utr_size`` and their UTR's ``start``, ``end`` and
            ``extension``.
    """
    if "annotated_max_size" in var:
        return var["utr_size"].to_numpy(np.int64) > var["annotated_max_size"].to_numpy(np.int64)
    annotated = var["end"].to_numpy(np.int64) - var["start"].to_numpy(np.int64) + 1
    annotated -= var["extension"].to_numpy(np.int64)
    return var["utr_size"].to_numpy(np.int64) > annotated


def mark_sites(var: pd.DataFrame) -> pd.DataFrame:
    """*var* with ``in_extension`` (see :func:`in_extension`) if its UTRs were extended."""
    if "extension" not in var.columns:
        return var
    var = var.copy()
    var["in_extension"] = in_extension(var)
    return var


def stop_at_ends(
    read_mappings: pd.DataFrame,
    regions: pd.DataFrame,
    utr_end: str,
    gap: int,
    clamp: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stop each UTR's extension where its read ends stop continuing the UTR's end.

    From the annotated end outwards, an extension reaches each next size with
    molecules (pooled over all observations) that is at most *gap* nt past the
    one before; the first longer gap ends it. The molecules past it are left
    out, or, for protocols that clamp positions past a UTR's end
    (Protocol.clamp_out_of_bounds), placed where it stops. A molecule that
    also has reads inside the annotated UTR (the ``ANNOTATED_SIZE`` column,
    for protocols that keep one molecule per UMI and UTR) takes the size
    those reads give instead, as it would without the extension: extending a
    UTR never loses a molecule. The region shrinks to where it stops.

    Args:
        read_mappings: The molecules (utr_name, observation_id, utr_size) of
            all the inputs.
        regions: The UTR reference they were mapped to, with ``extension``.
        utr_end: The end of the UTR that the protocol's reads mark, where the
            extensions are.
        gap: The longest stretch without read ends that an extension crosses.
        clamp: Whether to place the molecules past the stop at it, as the read
            loop places those past a UTR's end, instead of leaving them out.

    Returns:
        The molecules within the extensions where they stop, without the
        ``ANNOTATED_SIZE`` column, and the reference with each region's
        ``extension`` (and coordinates) where it stops: 0 for regions without
        read ends past their annotated end.
    """
    regions = regions.copy()
    annotated = (
        regions["end"] - regions["start"] + int(utr_end == "five_prime") - regions["extension"]
    )
    names = pd.Categorical(read_mappings["utr_name"])
    codes = names.codes
    annotated_or_nan = annotated.reindex(names.categories).to_numpy(np.float64)
    missing = np.isnan(annotated_or_nan)
    if missing.any() and missing[codes].any():
        absent = names.categories[missing].intersection(names.categories[np.unique(codes)])
        raise InputError(
            f"The read mappings hold UTRs that the UTR reference lacks ({listed(absent)}): "
            "give count the utr_reference_regions.parquet that map-reads stored with them."
        )
    annotated_per_name = np.nan_to_num(annotated_or_nan).astype(np.int64)
    past = read_mappings["utr_size"].to_numpy(np.int64) - annotated_per_name[codes]

    # The distinct sizes past the annotated end, by UTR and size.
    beyond = past > 0
    if CLIPPED in read_mappings:
        beyond &= ~read_mappings[CLIPPED].eq(True).to_numpy()
    ends = pd.DataFrame({"utr": codes[beyond], "past": past[beyond]})
    candidates = {}
    if CANDIDATES in read_mappings:
        candidates = {
            i: np.frombuffer(read_mappings[CANDIDATES].iat[i], dtype="<i4")
            for i in np.flatnonzero(read_mappings[CANDIDATES].notna())
        }
        alternatives = [
            (codes[i], size - annotated_per_name[codes[i]])
            for i, values in candidates.items()
            for size in values
        ]
        ends = pd.concat(
            [ends, pd.DataFrame(alternatives, columns=["utr", "past"])], ignore_index=True
        )
    ends = ends.drop_duplicates()
    ends = ends.sort_values(["utr", "past"], kind="stable")
    before = ends.groupby("utr", sort=False)["past"].shift(fill_value=0)
    broken = ((ends["past"] - before) > gap).groupby(ends["utr"], sort=False).cummax()
    reach_per_code = np.zeros(len(names.categories), dtype=np.int64)
    reached = ends[~broken].groupby("utr", sort=False)["past"].max()
    reach_per_code[reached.index.to_numpy()] = reached.to_numpy()

    within = past <= reach_per_code[codes]
    sizes = read_mappings["utr_size"]
    fallen_back = np.zeros(len(read_mappings), dtype=bool)
    if clamp:
        kept = read_mappings.copy()
        stop = annotated_per_name[codes] + reach_per_code[codes]
        kept["utr_size"] = np.minimum(sizes.to_numpy(), stop).astype(sizes.dtype)
        if FIRST_ALIGNED in kept:
            kept = kept[kept[FIRST_ALIGNED].fillna(0).to_numpy() <= stop]
    elif ANNOTATED_SIZE in read_mappings.columns:
        annotated_sizes = read_mappings[ANNOTATED_SIZE].to_numpy(copy=True)
        for i, values in candidates.items():
            limit = annotated_per_name[codes[i]] + reach_per_code[codes[i]]
            annotated_sizes[i] = next(
                (size for size in values if size <= limit), annotated_sizes[i]
            )
        fallen_back = ~within & (annotated_sizes >= 0)
        keep = within | fallen_back
        kept = read_mappings[keep].copy()
        kept["utr_size"] = np.where(within, sizes.to_numpy(), annotated_sizes)[keep].astype(
            sizes.dtype
        )
    else:
        kept = read_mappings[within]
    reach = pd.Series(reach_per_code, index=names.categories).reindex(regions.index).fillna(0)
    if FRAGMENT_OPTIONS in read_mappings:
        # Reconsider only fragments whose distal block lost support. Their
        # other mate must not have contributed to extension support twice.
        options = read_mappings[FRAGMENT_OPTIONS].dropna()
        missing_rows = options[~options.index.isin(kept.index)]
        limits = annotated + reach
        rescue = {}
        for index, encoded in missing_rows.items():
            for name, size, first in json.loads(encoded):
                limit = int(limits.at[name])
                if (first if clamp else size) <= limit:
                    rescue[index] = (name, min(size, limit))
                    break
        if rescue:
            fallen_back[read_mappings.index.get_indexer(list(rescue))] = True
            fallback = read_mappings.loc[list(rescue)].copy()
            fallback["utr_name"] = [value[0] for value in rescue.values()]
            fallback["utr_size"] = np.array(
                [value[1] for value in rescue.values()], dtype=sizes.dtype
            )
            kept = pd.concat([kept, fallback]).sort_index(kind="stable")
            kept["utr_name"] = pd.Categorical(kept["utr_name"])
    kept = kept.drop(
        columns=[ANNOTATED_SIZE, CANDIDATES, CLIPPED, FIRST_ALIGNED, FRAGMENT_OPTIONS],
        errors="ignore",
    )
    reach = reach.to_numpy(np.int64)
    cut = regions["extension"].to_numpy(np.int64) - reach
    lower = (regions["strand"].astype(str) == "+").to_numpy() == (utr_end == "five_prime")
    regions["start"] = regions["start"].to_numpy(np.int64) + np.where(lower, cut, 0)
    regions["end"] = regions["end"].to_numpy(np.int64) - np.where(lower, 0, cut)
    regions["extension"] = reach

    module_logger().info(
        "The read ends of %s UTRs continue past their annotated end: their extensions stop "
        "after a median of %s nt; %s of %s molecules lie past where they stop (%s), %s of "
        "them also inside the annotated UTR, where they are counted.",
        int((reach > 0).sum()),
        int(np.median(reach[reach > 0])) if (reach > 0).any() else 0,
        int((~within).sum()),
        len(read_mappings),
        "placed where they stop" if clamp else "left out",
        int(fallen_back.sum()),
    )
    return kept, regions
