"""
This module contains functions to get UTR sizes from Pandas DataFrames representing
BED files with UTR regions annotations

"""

from __future__ import annotations

import json
import logging
from array import array
from collections.abc import Collection, Sequence
from functools import partial
from itertools import compress
from typing import TYPE_CHECKING, Any, cast

# data handling tools
import joblib
import numpy as np
import pandas as pd
import pysam

# QOL tools
from tqdm import tqdm as std_tqdm

from utrcalling.core import barcode_filtering, helpers, inputs, umi_correction
from utrcalling.core.errors import InputError, listed
from utrcalling.core.helpers import (
    JOBLIB_DEFAULT_BACKEND,
    ensure_mapped_reads_dtypes,
)

# general tools
from utrcalling.core.module_log import module_logger
from utrcalling.core.protocol import Protocol, ProtocolFiveTenx, ProtocolSmartseq3, ProtocolTruseq
from utrcalling.core.utr_extension import (
    ANNOTATED_SIZE,
    CANDIDATES,
    CLIPPED,
    FIRST_ALIGNED,
    FRAGMENT_OPTIONS,
)

if TYPE_CHECKING:
    from pysam.libcalignedsegment import TagValue

tqdm = partial(std_tqdm, dynamic_ncols=True)

# What happens to the alignments in the UTR regions, in the order of the read
# loop's checks: the mapping summary of each BAM file. Each of the counts from
# "unmapped" to "no_umi" is skipped; "reads" are left and assigned to a UTR (of
# which "clamped_to_utr_end" were placed at its end), and deduplication leaves
# the "molecules".
MAPPING_STEPS = (
    "alignments",
    "unmapped",
    "other_mate",
    "not_proper_pair",
    "duplicate_flag",
    "secondary",
    "supplementary",
    "failed_qc",
    "ambiguous_fragments",
    "wrong_strand",
    "no_aligned_bases",
    "outside_utr",
    "no_barcode",
    "sample_barcode_mismatch",
    "no_umi",
    "reads",
    "clamped_to_utr_end",
    "molecules",
)


# ---------------------------------------------------------------------------
# Lightweight adapters so pysam reads satisfy the Protocol interface
# ---------------------------------------------------------------------------

_COMPLEMENT = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def _reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence."""
    return seq.translate(_COMPLEMENT)[::-1]


class _PySamReadAdapter:
    """Expose pysam sequence/name as protocol-compatible .read attributes.

    pysam returns the stored BAM sequence as-is, but protocols expect the
    *original* read sequence (reverse-complemented for reverse-strand reads).
    This adapter bridges the gap so protocol identity extraction sees the
    original read sequence.
    """

    __slots__ = ("name", "seq")

    def __init__(self, pysam_read: pysam.AlignedSegment) -> None:
        seq = pysam_read.query_sequence or ""
        if pysam_read.is_reverse:
            seq = _reverse_complement(seq)
        self.seq = seq
        self.name = pysam_read.query_name or ""


class _PySamAdapter:
    """Adapt a pysam AlignedSegment to the Protocol interface."""

    __slots__ = ("_get_tag", "read")

    def __init__(self, pysam_read: pysam.AlignedSegment) -> None:
        self.read = _PySamReadAdapter(pysam_read)
        self._get_tag = pysam_read.get_tag

    def optional_field(self, tag: str) -> TagValue:
        return self._get_tag(tag)


class _IntervalData:
    """Lightweight, picklable genomic interval for UTR regions.

    Stores the same fields that protocols use for UTR size calculations:
    chrom, start, end, strand, plus directional start/end (start_d, end_d).
    For a UTR extended past its annotated end (``--extend-utrs``),
    ``annotated_size`` is the longest size inside the annotated UTR, and
    ``extended`` whether it reaches past it.
    """

    __slots__ = (
        "annotated_size",
        "chrom",
        "end",
        "end_d",
        "extended",
        "gene",
        "left_limit",
        "right_limit",
        "start",
        "start_d",
        "strand",
    )

    def __init__(
        self,
        chrom: str,
        start: int,
        end: int,
        strand: str,
        annotated_size: int | None = None,
        extended: bool = False,
    ) -> None:
        self.chrom = str(chrom)
        self.start = start
        self.end = end
        self.strand = strand
        self.annotated_size = annotated_size
        self.extended = extended
        self.gene = ""
        self.left_limit = start
        self.right_limit = end
        # Directional start/end convention:
        # '+' strand: start_d = start, end_d = end
        # '-' strand: start_d = end - 1, end_d = start - 1
        if strand == "+":
            self.start_d = start
            self.end_d = end
        else:
            self.start_d = end - 1
            self.end_d = start - 1


class _UmiReads:
    """The reads of each distinct UMI of each 5' end, for the UMI error correction.

    A 5' end is a (UTR, observation, UTR size). Each interval numbers its 5'
    ends in order of observation and size, after those of the intervals before
    it, so the numbers do not depend on the order of the reads.
    """

    __slots__ = ("n_sites", "reads", "sites", "umis")

    def __init__(self) -> None:
        self.umis = array("q")  # encoded (see umi_correction.encode_umi)
        self.reads = array("q")
        self.sites = array("q")
        self.n_sites = 0

    def add(self, read_umis: list[str], read_info: list[list[Any]]) -> list[list[Any]]:
        """Count the reads of each (barcode, UMI, UTR size) of an interval.

        Args:
            read_umis: The UMI of each read.
            read_info: The barcodes and the UTR sizes of the reads.

        Returns:
            The barcodes and UTR sizes of each distinct (barcode, UMI, UTR size),
            in the order of their first read, as :func:`deduplicate_reads_by_position`
            keeps them.
        """
        counts: dict[tuple[str, str, int], int] = {}
        for key in zip(read_info[0], read_umis, read_info[1], strict=True):
            counts[key] = counts.get(key, 0) + 1
        ends = sorted({(barcode, size) for barcode, _, size in counts})
        site_of = {end: self.n_sites + number for number, end in enumerate(ends)}
        self.n_sites += len(ends)
        barcodes: list[str] = []
        sizes: list[int] = []
        for (barcode, umi, size), reads in counts.items():
            barcodes.append(barcode)
            sizes.append(size)
            self.umis.append(umi_correction.encode_umi(umi))
            self.reads.append(reads)
            self.sites.append(site_of[barcode, size])
        return [barcodes, sizes]


# ---------------------------------------------------------------------------
# Interval processing (picklable top-level function for joblib)
# ---------------------------------------------------------------------------


def _fragment_limits(intervals: Sequence[_IntervalData]) -> None:
    """Bound the span in which a fragment cannot touch another target.

    Compute this once over all targets, before partitioning workers. Most
    fragments need no cross-worker identity and can be forgotten locally.
    """
    by_chrom: dict[str, list[_IntervalData]] = {}
    for region in intervals:
        by_chrom.setdefault(region.chrom, []).append(region)
    for targets in by_chrom.values():
        targets.sort(key=lambda iv: iv.start)
        highest_end = 0
        for position, region in enumerate(targets):
            region.left_limit = highest_end
            highest_end = max(highest_end, region.end)
            region.right_limit = (
                targets[position + 1].start if position + 1 < len(targets) else 2**63 - 1
            )


class _Evidence:
    """Sparse per-row evidence needed after mapping, including across worker batches."""

    def __init__(self) -> None:
        self.candidates: dict[int, bytes] = {}
        self.fragments: dict[int, str] = {}
        self.overlap: dict[int, int] = {}
        self.clipped: set[int] = set()

    def extend(self, other: _Evidence, offset: int) -> None:
        """Shift the local row numbers of a worker into the combined table."""
        self.candidates.update((row + offset, value) for row, value in other.candidates.items())
        self.fragments.update((row + offset, value) for row, value in other.fragments.items())
        self.overlap.update((row + offset, value) for row, value in other.overlap.items())
        self.clipped.update(row + offset for row in other.clipped)


def _resolve_fragments(
    mappings: pd.DataFrame,
    intervals: dict[str, _IntervalData],
    evidence: _Evidence,
    stats: dict[str, int],
    names: list[str],
    sizes: list[int],
) -> pd.DataFrame:
    """Resolve cross-block fragments once, after combining all workers.

    The reference consists of disjoint blocks on each strand. Within a
    single gene their genomic order gives the 3' direction, even when the
    distal mate has a smaller local size than the proximal mate.
    """
    identities = pd.Series(evidence.fragments)
    repeated = identities[identities.duplicated(keep=False)]
    discard = set(repeated.index)
    alternatives: dict[int, str] = {}
    competing: dict[str, list[int]] = {}
    for row, identity in repeated.items():
        competing.setdefault(identity, []).append(row)
    for rows in competing.values():
        blocks = {row: intervals[names[row]] for row in rows}
        loci = {(iv.chrom, iv.strand, iv.gene) for iv in blocks.values()}
        first = blocks[rows[0]]
        if len(loci) != 1 or not first.gene or "," in first.gene:
            stats["ambiguous_fragments"] += 1
            continue
        distal, *others = sorted(
            blocks, key=lambda row: blocks[row].start, reverse=first.strand == "+"
        )
        discard.remove(distal)
        # A distal mate lying only in a proposed extension can disappear
        # when count pools the libraries and determines the supported ends.
        block = blocks[distal]
        if (
            block.extended
            and block.annotated_size is not None
            and sizes[distal] > block.annotated_size
        ):
            alternatives[distal] = json.dumps(
                [(names[row], int(sizes[row]), int(evidence.overlap.get(row, 0))) for row in others]
            )
    if alternatives:
        mappings[FRAGMENT_OPTIONS] = pd.Series(alternatives, dtype=object)
    resolved = mappings.drop(index=list(discard)).reset_index(drop=True)
    stats["molecules"] = len(resolved)
    return resolved


def _process_interval_batch(
    bam_path: str,
    interval_batch: list[tuple[str, _IntervalData]],
    protocol: Protocol,
    read: str,
    batch_idx: str | None,
    show_progress: bool = False,
) -> tuple[
    list[str], list[str], list[int], dict[str, int], _UmiReads | None, list[int] | None, _Evidence
]:
    """Process a batch of UTR intervals from a BAM file.

    Each call opens its own pysam file handle so the function is safe for
    use inside joblib workers.

    Args:
        bam_path: Path to an indexed BAM file.
        interval_batch: List of (utr_name, _IntervalData) pairs.
        protocol: A Protocol instance.
        read: Which mate to use (``'first'``, ``'second'``, or ``'any'``).
        batch_idx: Optional batch index for observation ID.
        show_progress: Whether to show a tqdm progress bar.

    Returns:
        A tuple of (utr_names, observation_ids, utr_sizes, mapping_stats,
        umi_reads, annotated_sizes, evidence), where mapping_stats counts the alignments
        at each of MAPPING_STEPS. With the protocol's UMI error correction, the
        rows are the distinct UMIs of each 5' end, whose reads umi_reads holds
        (None without it), and their molecules are counted before the
        correction. For protocols that keep one molecule per UMI and UTR
        (keep_first, keep_max) on UTRs with an annotated size (see
        _IntervalData), annotated_sizes holds each molecule's size from its
        reads inside the annotated UTR alone, by the same rule (-1 if it has
        none there): what the molecule would be without the extension. None
        otherwise.
    """
    # Bitmask flag filtering — varies by read-in-pair mode
    any_read = read == "any"
    if any_read:
        required_flags = 0  # no paired-end requirements
        excluded_flags = 0x100 | 0x400 | 0x4  # secondary + duplicate + unmapped
    else:
        read_flag = 0x40 if read == "first" else 0x80
        required_flags = 0x2 | read_flag  # proper_pair + correct mate
        excluded_flags = 0x100 | 0x400 | 0x4  # secondary + duplicate + unmapped

    mapping_stats = dict.fromkeys(MAPPING_STEPS, 0)
    evidence = _Evidence()
    paired_library = isinstance(protocol, ProtocolTruseq)

    # Cache protocol method lookups as local variables
    check_strand = protocol.check_strand_matches
    get_identity = protocol.get_reads_identity
    get_utr_size = protocol.get_utr_size_from_read
    get_obs_id = protocol.get_observation_id
    whitelist = protocol.barcode_whitelist
    allowed = (
        set(whitelist) if whitelist is not None and not protocol._reads_have_batch_suffix else set()
    )
    resolved: dict[str, str] = {}
    expected_barcode = None
    if isinstance(protocol, ProtocolSmartseq3) and whitelist is not None:
        # A modified Smart-seq BAM represents one sample, even when the
        # annotation table lists other samples from the same sequencing batch.
        if protocol.sample_names is None or bam_path not in protocol.sample_names:
            raise InputError(
                f"No sample_id of the annotations file is in the path of {bam_path}: a "
                "modified Smart-seq BAM file needs its sample's ID in its name or folder."
            )
        sample = protocol.sample_names[bam_path]
        rows = protocol.annotations
        # One row per sample: Protocol.get_sample_names refuses a sample listed twice.
        expected_barcode = rows.loc[
            rows[protocol._get_sample_column()].astype(str) == sample, protocol.barcode_column_name
        ].item()
    get_read_pos = protocol.get_read_position
    get_frag_pos = protocol.get_fragment_position
    has_umi = protocol.has_umi
    dedup_strat = protocol.dedup_strategy
    # Hoisted out of the read loop so protocols that do not opt in pay nothing.
    use_fragment = protocol.uses_fragment_position
    clamp_bounds = protocol.clamp_out_of_bounds
    dedup_fragments = dedup_strat == "fragment"
    umi_reads = _UmiReads() if protocol.umi_error_correction else None
    # One molecule per UMI and UTR, whose size may come from a read in a UTR's
    # extension (--extend-utrs): also keep what its reads inside the annotated
    # UTR give, for where the extension stops (utr_extension.stop_at_ends).
    track = (
        has_umi
        and dedup_strat in ("keep_first", "keep_max")
        and any(interval.annotated_size is not None for _, interval in interval_batch)
    )
    all_annotated_sizes: list[int] | None = [] if track else None

    all_utr_names: list[str] = []
    all_observation_ids: list[str] = []
    all_utr_sizes: list[int] = []

    iterator = (
        tqdm(interval_batch, colour="#ffb700", ascii=" ■", desc="Interval: ")
        if show_progress
        else interval_batch
    )

    with pysam.AlignmentFile(bam_path, "rb") as bam_file:
        contigs = set(bam_file.references)
        for name, interval in iterator:
            # Pre-extract interval fields once per interval
            iv_chrom = interval.chrom
            iv_start = interval.start
            iv_end = interval.end
            iv_strand = interval.strand
            iv_start_d = interval.start_d
            iv_end_d = interval.end_d
            if protocol.utr_end == "three_prime":
                iv_end_d += -1 if iv_strand == "+" else 1
            # The longest size inside the annotated UTR, if the UTR reaches past it.
            annotated_size = interval.annotated_size if interval.extended else None

            read_barcodes: list[str] = []
            read_umis: list[str] = []
            fragments: dict[str, int] = {}
            row_base = len(all_utr_names)
            utr_sizes_from_reads: list[int] = []

            if iv_chrom not in contigs:
                continue
            for aln in bam_file.fetch(iv_chrom, iv_start, iv_end):
                mapping_stats["alignments"] += 1
                # Fast-path flag check
                flag = aln.flag
                if flag & 0x800:
                    mapping_stats["supplementary"] += 1
                    continue
                if flag & 0x200:
                    mapping_stats["failed_qc"] += 1
                    continue
                if any_read:
                    if flag & excluded_flags:
                        if flag & 0x4:
                            mapping_stats["unmapped"] += 1
                        elif flag & 0x400:
                            mapping_stats["duplicate_flag"] += 1
                        else:  # 0x100, the last excluded flag
                            mapping_stats["secondary"] += 1
                        continue
                else:
                    if (flag & required_flags) != required_flags or (flag & excluded_flags):
                        if flag & 0x4:  # placed at its mate's position
                            mapping_stats["unmapped"] += 1
                        elif not (flag & read_flag):
                            mapping_stats["other_mate"] += 1
                        elif not (flag & 0x2):
                            mapping_stats["not_proper_pair"] += 1
                        elif flag & 0x400:
                            mapping_stats["duplicate_flag"] += 1
                        else:  # 0x100, the last excluded flag
                            mapping_stats["secondary"] += 1
                        continue
                # Strand check (inlined)
                # R2 has the opposite strand relationship to RNA from R1.
                reverse = aln.is_reverse ^ bool(paired_library and flag & 0x80)
                read_strand = "-" if reverse else "+"
                if not check_strand(read_strand, iv_strand):
                    mapping_stats["wrong_strand"] += 1
                    continue
                # Position extraction (protocol-controlled)
                ref_end = aln.reference_end
                if ref_end is None:  # no aligned bases, so no position
                    mapping_stats["no_aligned_bases"] += 1
                    continue
                if not aln.get_overlap(iv_start, iv_end):
                    mapping_stats["no_aligned_bases"] += 1
                    continue
                if use_fragment:
                    tlen = aln.template_length
                    mate_is_usable = bool(
                        (flag & 0x2)  # proper pair
                        and not (flag & 0x8)  # mate mapped
                        and aln.next_reference_id == aln.reference_id
                        and tlen != 0
                    )
                    read_pos = get_frag_pos(
                        aln.reference_start,
                        ref_end - 1,
                        aln.is_reverse,
                        iv_strand,
                        aln.next_reference_start,
                        tlen,
                        mate_is_usable,
                    )
                else:
                    read_pos = get_read_pos(
                        aln.reference_start,
                        ref_end - 1,
                        aln.is_reverse,
                        iv_strand,
                    )
                    # Reference spans can end in D or N. Only materialize the
                    # aligned blocks when the chosen end lacks a read base.
                    if not aln.get_overlap(read_pos, read_pos + 1):
                        blocks = aln.get_blocks()
                        read_pos = get_read_pos(
                            blocks[0][0], blocks[-1][1] - 1, aln.is_reverse, iv_strand
                        )
                unclipped = read_pos
                # Position bounds check. Fragment-positioned protocols clamp
                # onto the UTR's distal boundary instead of dropping, so that
                # fragments reaching past the annotated 3' end are not lost —
                # dropping them would bias every distribution proximally.
                if iv_strand == "+":
                    if read_pos < iv_start_d:
                        mapping_stats["outside_utr"] += 1
                        continue
                    if read_pos > iv_end_d:
                        if not clamp_bounds:
                            mapping_stats["outside_utr"] += 1
                            continue
                        read_pos = iv_end_d
                        mapping_stats["clamped_to_utr_end"] += 1
                else:
                    if read_pos > iv_start_d:
                        mapping_stats["outside_utr"] += 1
                        continue
                    if read_pos < iv_end_d:
                        if not clamp_bounds:
                            mapping_stats["outside_utr"] += 1
                            continue
                        read_pos = iv_end_d
                        mapping_stats["clamped_to_utr_end"] += 1
                # Identity extraction via adapter (only for reads that pass all checks)
                adapter = _PySamAdapter(aln)
                read_umi, read_barcode = get_identity(alignment=adapter, bam_name=bam_path)
                if not read_barcode:
                    mapping_stats["no_barcode"] += 1
                    continue
                observation_id = get_obs_id(read_barcode, batch_idx)
                if allowed:
                    if observation_id not in resolved:
                        resolved[observation_id] = barcode_filtering.correct_barcode(
                            observation_id, allowed
                        )
                    observation_id = resolved[observation_id]
                # Check uniqueness against the full batch first. Restricting
                # rescue to one key could turn a neighbour's exact tag into ours.
                if expected_barcode is not None and observation_id != expected_barcode:
                    mapping_stats["sample_barcode_mismatch"] += 1
                    continue
                if has_umi:
                    if not read_umi:
                        mapping_stats["no_umi"] += 1
                        continue
                    read_umis.append(read_umi)
                utr_size = get_utr_size(read_pos, interval)
                if dedup_fragments or (paired_library and aln.is_paired):
                    key = (
                        (str(aln.get_tag("RG")) if aln.has_tag("RG") else "")
                        + "\t"
                        + str(aln.query_name)
                    )
                    row = fragments.setdefault(key, len(read_barcodes))
                    absolute = row_base + row
                    # Unknown mate spans must be checked conservatively.
                    reliable = bool(
                        flag & 0x2
                        and aln.template_length
                        and aln.next_reference_id == aln.reference_id
                    )
                    left = (
                        min(aln.reference_start, aln.next_reference_start)
                        if reliable
                        else aln.reference_start
                    )
                    right = max(ref_end, left + abs(aln.template_length))
                    if (
                        (aln.is_paired and not reliable)
                        or left < interval.left_limit
                        or right > interval.right_limit
                    ):
                        evidence.fragments[absolute] = key
                    if clamp_bounds and annotated_size is not None:
                        # The nearest aligned base in either mate determines
                        # whether there is still support after shortening.
                        first = min(
                            max(left - iv_start, 0) if iv_strand == "+" else max(iv_end - right, 0)
                            for left, right in aln.get_blocks()
                            if right > iv_start and left < iv_end
                        )
                        if first <= annotated_size:
                            evidence.overlap.pop(absolute, None)
                        elif row == len(read_barcodes) or absolute in evidence.overlap:
                            evidence.overlap[absolute] = min(
                                first, evidence.overlap.get(absolute, first)
                            )
                        if read_pos != unclipped:
                            evidence.clipped.add(absolute)
                    if row < len(read_barcodes):
                        utr_sizes_from_reads[row] = max(utr_sizes_from_reads[row], utr_size)
                        mapping_stats["reads"] += 1
                        continue
                read_barcodes.append(observation_id)
                utr_sizes_from_reads.append(utr_size)
            # Deduplicate or pass through
            if read_barcodes:
                if has_umi and read_umis:
                    # With the UMIs too when tracking, to find each molecule's reads.
                    read_info: list[list[Any]] = [read_barcodes, utr_sizes_from_reads]
                    if track:
                        read_info.append(read_umis)
                    if dedup_strat == "keep_max":
                        mapped_read_information = deduplicate_reads_keep_max(
                            read_umis=read_umis, read_info=read_info
                        )
                    elif dedup_strat == "position":
                        if umi_reads is not None:  # kept apart until the correction
                            mapped_read_information = umi_reads.add(
                                read_umis, [read_barcodes, utr_sizes_from_reads]
                            )
                        else:
                            mapped_read_information = deduplicate_reads_by_position(
                                read_umis=read_umis,
                                read_info=[read_barcodes, utr_sizes_from_reads],
                            )
                    else:
                        mapped_read_information = deduplicate_reads(
                            read_umis=read_umis, read_info=read_info
                        )
                    if all_annotated_sizes is not None:
                        all_annotated_sizes.extend(
                            _annotated_sizes(
                                mapped_read_information,
                                read_umis,
                                read_barcodes,
                                utr_sizes_from_reads,
                                annotated_size,
                                dedup_strat,
                                evidence,
                                row_base,
                            )
                        )
                else:
                    mapped_read_information = [read_barcodes, utr_sizes_from_reads]

                # Extend flat accumulators
                n_reads = len(mapped_read_information[0])
                mapping_stats["reads"] += len(read_barcodes)
                mapping_stats["molecules"] += n_reads
                all_utr_names.extend([name] * n_reads)
                all_observation_ids.extend(mapped_read_information[0])
                all_utr_sizes.extend(mapped_read_information[1])

    return (
        all_utr_names,
        all_observation_ids,
        all_utr_sizes,
        mapping_stats,
        umi_reads,
        all_annotated_sizes,
        evidence,
    )


def _annotated_sizes(
    molecules: list[list[Any]],
    read_umis: list[str],
    read_barcodes: list[str],
    read_sizes: list[int],
    annotated_size: int | None,
    dedup_strategy: str,
    evidence: _Evidence,
    row_base: int,
) -> list[int]:
    """Each molecule's size from its reads inside the annotated UTR alone (-1 if none).

    Args:
        molecules: The molecules of one UTR, as the deduplication keeps them:
            barcodes, sizes and UMIs.
        read_umis, read_barcodes, read_sizes: The UTR's reads.
        annotated_size: The longest size inside the annotated UTR; None if the
            UTR does not reach past it, so that every read is inside.
        dedup_strategy: keep_first or keep_max, as for *molecules*.
    """
    if annotated_size is None:
        return list(molecules[1])
    # Retain alternative distal ends only for molecules where the final
    # window may change the choice. The order is the protocol's preference.
    keys = list(zip(molecules[0], molecules[2], strict=True))
    inside: dict[tuple[str, str], int] = {}
    outside: dict[tuple[str, str], dict[int, None]] = {}
    for barcode, umi, size in zip(read_barcodes, read_umis, read_sizes, strict=True):
        key = barcode, umi
        if size > annotated_size:
            # For keep_first the first annotated read outranks all later
            # candidates, including ends inside the final extension.
            if dedup_strategy == "keep_max" or key not in inside:
                outside.setdefault(key, {})[size] = None
        elif key not in inside or (dedup_strategy == "keep_max" and size > inside[key]):
            inside[key] = size
    for i, key in enumerate(keys):
        ends = outside.get(key, {})
        if len(ends) > 1:
            # A compact binary column round-trips through Parquet without
            # allocating a Python list per row. Preserve preference order.
            ordered = sorted(ends, reverse=True) if dedup_strategy == "keep_max" else list(ends)
            evidence.candidates[row_base + i] = np.asarray(ordered, dtype="<i4").tobytes()
    return [inside.get(key, -1) for key in keys]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_utr_intervals(utr_regions: pd.DataFrame) -> dict[str, _IntervalData]:
    """Build a dict mapping UTR names to genomic interval objects.

    Args:
        utr_regions: UTR reference DataFrame with columns chrom, start, end, strand,
            indexed by utr_name.

    Returns:
        A dict of {utr_name: _IntervalData}.
    """
    logger = module_logger()
    intervals = dict()

    logger.info("Generating genomic interval for UTR number")
    utrs = utr_regions.itertuples()
    track = utr_regions.attrs.get("utr_reference", {}).get("extension_gap") != "none"
    extended = "extension" in utr_regions.columns  # --extend-utrs
    for utr in tqdm(utrs, total=len(utr_regions), colour="#ffb700", ascii=" ■", desc="UTR: "):
        if extended:
            intervals[utr.Index] = _IntervalData(
                utr.chrom,
                utr.start - 1,
                utr.end,
                utr.strand,
                annotated_size=utr.annotated_max_size if track else None,
                extended=utr.extension > 0,
            )
        else:
            intervals[utr.Index] = _IntervalData(utr.chrom, utr.start - 1, utr.end, utr.strand)
        # Keep the actual gene ID. UTR names can have numeric suffixes,
        # and a merged block can contain several comma-separated genes.
        gene = getattr(utr, "name", None)
        if pd.notna(gene) and str(gene) != ".":
            intervals[utr.Index].gene = str(gene)
    return intervals


def check_alignments(bams: Sequence[str], chromosomes: Collection[str] | None = None) -> None:
    """Check the BAM files before any work: each must be a BAM file with an index.

    Args:
        bams: The paths of the BAM files, as the user gave them.
        chromosomes: The UTR reference's chromosomes, which each BAM file must
            share at least one of; None to leave them unchecked.

    Raises:
        MissingFileError: If a BAM file does not exist.
        InputError: If a file is not a BAM file, has no index, or shares no
            chromosome with *chromosomes*.
    """
    for bam in bams:
        file = inputs.require_file(bam, "BAM file")
        verbosity = pysam.set_verbosity(0)  # htslib's own messages would repeat ours
        try:
            with pysam.AlignmentFile(str(file), "rb") as alignments:
                indexed = alignments.has_index()
                references = alignments.references
        except (OSError, ValueError) as error:
            kind = inputs.file_kind(file)
            reason = f"it is {kind}" if kind else str(error)
            raise InputError(f"{bam} could not be read as a BAM file: {reason}.") from error
        finally:
            pysam.set_verbosity(verbosity)
        if not indexed:
            raise InputError(
                f"{bam} has no index (.bai) next to it: sort it if it is not, and index "
                f"it with samtools index {bam}."
            )
        if chromosomes is not None and not set(references).intersection(chromosomes):
            raise InputError(
                f"{bam} shares no chromosome with the UTRs of the GTF: it has "
                f"{listed(references)}, and the GTF {listed(sorted(chromosomes))}. Give the "
                "GTF of the genome assembly that the reads were aligned to, with the same "
                "chromosome names (chr1 is not 1)."
            )


def map_reads_to_utr(
    bam: str,
    intervals: dict[str, _IntervalData],
    protocol: Protocol,
    read: str = "first",
    batch_idx: str | None = None,
    parallel: bool = True,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Extract reads from a BAM file and map them to UTR intervals.

    Iterates over each UTR interval, extracts matching reads, deduplicates
    by UMI per barcode, and returns a flat DataFrame of molecules.

    When *parallel* is True and there are more than 50 intervals, processing
    is distributed across CPU cores via joblib.

    Args:
        bam: Path to a BAM alignment file.
        intervals: Dict of {utr_name: _IntervalData} from generate_utr_intervals.
        protocol: A Protocol instance for read parsing and identity extraction.
        read: Which mate to use ('first' or 'second').
        batch_idx: Optional batch index for observation ID suffixing.
        parallel: If True, parallelize across intervals when >50. Set to False
            when already inside a joblib worker (multi-BAM path) to prevent
            nested parallelism.
        n_jobs: Worker process count. ``None`` falls back to JOBLIB_DEFAULT_N_JOBS.
            Non-positive values resolve to ``get_number_cores(left_out=1)``.

    Returns:
        A flat DataFrame with columns (utr_name, observation_id, utr_size),
        using Categorical dtypes for string columns and int32 for sizes. Its
        ``attrs["mapping_summary"]`` counts the alignments at each of
        MAPPING_STEPS, and ``attrs["mapping_settings"]`` holds the protocol's
        settings that decide the molecules (see :func:`mapping_settings`). With
        the protocol's UMI error correction, ``attrs["umi_error_model"]`` holds
        the BAM file's model (see :func:`correct_umi_errors`).
    """
    logger = module_logger()
    logger.info("Extracting reads from %s and mapping them to the reference UTR", bam)

    # _IntervalData is already picklable — no conversion needed
    interval_items = list(intervals.items())
    if isinstance(protocol, ProtocolTruseq):
        _fragment_limits(list(intervals.values()))
    chromosomes = {iv.chrom for iv in intervals.values()}
    check_alignments([bam], chromosomes)
    with pysam.AlignmentFile(bam, "rb") as source:
        absent = sorted(chromosomes - set(source.references))
        if absent:
            logger.warning(
                "%s lacks %s of the chromosomes with UTRs (%s): no read of it maps to their UTRs",
                bam,
                len(absent),
                listed(absent),
            )
    if parallel and len(interval_items) > 50:
        # Parallel path — split intervals across workers. Resolve n_jobs first
        # so batch sizing matches the worker count actually used.
        n_workers = helpers.resolve_n_jobs(n_jobs)
        batch_size = max(1, len(interval_items) // (n_workers * 4))
        batches = [
            interval_items[i : i + batch_size] for i in range(0, len(interval_items), batch_size)
        ]

        try:
            results = joblib.Parallel(n_jobs=n_workers, backend=JOBLIB_DEFAULT_BACKEND)(
                joblib.delayed(_process_interval_batch)(
                    bam, batch, protocol, read, batch_idx, show_progress=False
                )
                for batch in batches
            )
        finally:
            helpers.shutdown_joblib_pool()

        # Merge results from all workers
        all_utr_names: list[str] = []
        all_observation_ids: list[str] = []
        all_utr_sizes: list[int] = []
        mapping_stats = dict.fromkeys(MAPPING_STEPS, 0)
        umi_reads = []
        all_annotated_sizes: list[int] | None = None
        evidence = _Evidence()
        for utr_names, obs_ids, utr_sizes, stats, batch_umi_reads, annotated, extra in results:
            evidence.extend(extra, len(all_utr_names))
            all_utr_names.extend(utr_names)
            all_observation_ids.extend(obs_ids)
            all_utr_sizes.extend(utr_sizes)
            for step, count in stats.items():
                mapping_stats[step] += count
            umi_reads.append(batch_umi_reads)
            if annotated is not None:
                all_annotated_sizes = all_annotated_sizes or []
                all_annotated_sizes.extend(annotated)
    else:
        # Sequential path — single batch with progress bar
        (
            all_utr_names,
            all_observation_ids,
            all_utr_sizes,
            mapping_stats,
            batch_umi_reads,
            all_annotated_sizes,
            evidence,
        ) = _process_interval_batch(
            bam, interval_items, protocol, read, batch_idx, show_progress=True
        )
        umi_reads = [batch_umi_reads]

    if (
        isinstance(protocol, ProtocolFiveTenx)
        and mapping_stats["alignments"]
        and mapping_stats["other_mate"] == mapping_stats["alignments"]
    ):
        raise InputError(
            f"{bam} has no aligned read 1 (R1) in the UTRs, and 5prime10x measures the 5' "
            "ends by it: give a BAM file of paired alignments, with read 1."
        )
    umi_error_model = None
    if protocol.umi_error_correction:
        keep, umi_error_model = correct_umi_errors(
            cast("list[_UmiReads]", umi_reads), cast("int", protocol.umi_length)
        )
        all_utr_names = list(compress(all_utr_names, keep))
        all_observation_ids = list(compress(all_observation_ids, keep))
        all_utr_sizes = list(compress(all_utr_sizes, keep))
        mapping_stats["molecules"] -= cast("int", umi_error_model["umis_removed"])

    utr_mappings = pd.DataFrame(
        {
            "utr_name": all_utr_names,
            "observation_id": all_observation_ids,
            "utr_size": all_utr_sizes,
        }
    )
    utr_mappings = ensure_mapped_reads_dtypes(utr_mappings)
    if all_annotated_sizes is not None:  # for where the UTR extensions stop
        utr_mappings[ANNOTATED_SIZE] = np.array(all_annotated_sizes, dtype=np.int32)
    if evidence.candidates:
        utr_mappings[CANDIDATES] = pd.Series(evidence.candidates, dtype=object)
    if evidence.overlap or evidence.clipped:
        utr_mappings[FIRST_ALIGNED] = (
            pd.Series(evidence.overlap, dtype=np.int32)
            .reindex(utr_mappings.index, fill_value=0)
            .astype(np.int32)
        )
        utr_mappings[CLIPPED] = utr_mappings.index.isin(evidence.clipped)
    if evidence.fragments:
        utr_mappings = _resolve_fragments(
            utr_mappings, intervals, evidence, mapping_stats, all_utr_names, all_utr_sizes
        )
    utr_mappings.attrs["mapping_summary"] = mapping_stats
    utr_mappings.attrs["mapping_settings"] = mapping_settings(protocol)
    if umi_error_model is not None:
        utr_mappings.attrs["umi_error_model"] = umi_error_model

    # most performant method to log
    logger.info("Mapping statistics: %s", mapping_stats)
    _warn_about_missing_umis(bam, mapping_stats, protocol)
    if umi_error_model is not None:
        _log_umi_error_model(bam, umi_error_model, mapping_stats["molecules"])
    if logger.isEnabledFor(logging.DEBUG):
        import psutil

        logger.debug(
            "Size of mapped reads object in bytes: %s \nMemory usage: %s",
            int(utr_mappings.memory_usage(deep=True).sum()),
            psutil.virtual_memory().percent,
        )

    return utr_mappings


def mapping_settings(protocol: Protocol) -> dict[str, str | int | bool]:
    """The settings of *protocol* that decide which molecules the read mappings hold.

    ``dedup_strategy``: how duplicates were removed (``none`` without UMIs or
    fragments); ``umi_length``, for the protocols that take one: the UMIs'
    length in nt, or ``any``; ``umi_error_correction``, only when it is on.
    """
    settings: dict[str, str | int | bool] = {"dedup_strategy": protocol.deduplication}
    if protocol.takes_umi_length:
        settings["umi_length"] = "any" if protocol.umi_length is None else protocol.umi_length
    if protocol.umi_error_correction:
        settings["umi_error_correction"] = True
        settings["umi_error_algorithm"] = umi_correction.ALGORITHM
    return settings


def correct_umi_errors(
    umi_reads: Sequence[_UmiReads], umi_length: int
) -> tuple[np.ndarray, dict[str, float | bool | int]]:
    """Which distinct UMIs of a BAM file's 5' ends are molecules (see core.umi_correction).

    One model per BAM file, a library, fitted on all its 5' ends. UTR regions do
    not overlap on a strand and 5' protocols are stranded, so each genomic 5'
    end is one 5' end here, and enters the model once.

    Args:
        umi_reads: The reads of the distinct UMIs, from each batch of intervals
            in order.
        umi_length: The UMIs' length.

    Returns:
        A boolean per distinct UMI, in the order of the batches, True for the
        kept ones; and the model: ``error_rate_per_base``,
        ``default_error_rate_used``, ``effective_umi_space_share`` and
        ``umis_removed``.
    """
    sites = []
    offset = 0
    for part in umi_reads:
        sites.append(np.frombuffer(part.sites, dtype=np.int64) + offset)
        offset += part.n_sites
    return umi_correction.correct(
        np.concatenate(sites),
        np.concatenate([np.frombuffer(part.umis, dtype=np.int64) for part in umi_reads]),
        np.concatenate([np.frombuffer(part.reads, dtype=np.int64) for part in umi_reads]),
        umi_length,
    )


def _log_umi_error_model(bam: str, model: dict[str, float | bool | int], molecules: int) -> None:
    """Log the UMI error correction of a BAM file; warn if it had to assume the error rate."""
    logger = module_logger()
    logger.info(
        "UMI error correction of %s: %d of %d distinct UMIs removed as errors (UMI error "
        "rate %.2g per base; the UMIs use %.0f%% of the UMI space)",
        bam,
        model["umis_removed"],
        molecules + cast("int", model["umis_removed"]),
        model["error_rate_per_base"],
        100 * cast("float", model["effective_umi_space_share"]),
    )
    if model["default_error_rate_used"]:
        logger.warning(
            "Too few UMIs with %d or more reads at 5' ends with %d to %d UMIs in %s to measure "
            "the UMI error rate (a small library?): the default rate of %.2g per base was used",
            umi_correction.PARENT_READS,
            *umi_correction.SPARSE_UMIS,
            bam,
            umi_correction.DEFAULT_ERROR_RATE,
        )


def _warn_about_missing_umis(bam: str, mapping_stats: dict[str, int], protocol: Protocol) -> None:
    """Warn when most reads that reached the UMI check had none the protocol can read."""
    checked = mapping_stats["no_umi"] + mapping_stats["reads"]
    if mapping_stats["no_umi"] > checked / 2:
        length = f" of {protocol.umi_length} nt" if protocol.umi_length is not None else ""
        hint = " Check the UMI length (--umi-length)." if protocol.takes_umi_length else ""
        module_logger().warning(
            "%d of the %d reads of %s have no UMI%s that the protocol can read: they "
            "were skipped (no_umi).%s",
            mapping_stats["no_umi"],
            checked,
            bam,
            length,
            hint,
        )


def deduplicate_reads(read_umis: list[str], read_info: list[list[Any]]) -> list[list[Any]]:
    """Remove PCR duplicates by keeping the first occurrence of each (barcode, UMI) pair.

    Args:
        read_umis: List of UMI strings, one per read.
        read_info: List of parallel lists (barcodes, sizes, ...) to be filtered
            in sync with read_umis.

    Returns:
        A filtered copy of read_info with duplicate (barcode, UMI) pairs removed.
    """
    barcodes = read_info[0]
    umis_unique: dict[str, set[str]] = {barcode: set() for barcode in barcodes}
    idx_unique = []
    for idx, (umi, barcode) in enumerate(zip(read_umis, barcodes, strict=True)):
        barcode_umis = umis_unique[barcode]
        if umi not in barcode_umis:
            idx_unique.append(idx)
            barcode_umis.add(umi)
    read_info_output = [[element[i] for i in idx_unique] for element in read_info]
    return read_info_output


def deduplicate_reads_keep_max(read_umis: list[str], read_info: list[list[Any]]) -> list[list[Any]]:
    """Remove PCR duplicates by keeping the entry with the largest UTR size
    for each (barcode, UMI) pair.

    For standard protocols where different tagmentation events on PCR copies
    of the same cDNA molecule produce fragments with the same UMI but
    different lengths, the longest fragment gives the best estimate of the
    3'UTR terminus.

    Args:
        read_umis: List of UMI strings, one per read.
        read_info: List of parallel lists — ``read_info[0]`` must be barcodes,
            ``read_info[1]`` must be utr_sizes (int). Additional lists are
            filtered in sync.

    Returns:
        A filtered copy of *read_info* with one entry per unique
        (barcode, UMI) pair — the one with the maximum UTR size.
    """
    barcodes = read_info[0]
    utr_sizes = read_info[1]
    # Track the best (largest-size) index per (barcode, UMI)
    best: dict[tuple[str, str], int] = {}
    for idx, (umi, barcode, size) in enumerate(zip(read_umis, barcodes, utr_sizes, strict=True)):
        key = (barcode, umi)
        if key not in best or size > utr_sizes[best[key]]:
            best[key] = idx
    idx_unique = sorted(best.values())
    return [[element[i] for i in idx_unique] for element in read_info]


def deduplicate_reads_by_position(
    read_umis: list[str], read_info: list[list[Any]]
) -> list[list[Any]]:
    """Remove PCR duplicates by keeping the first read of each (barcode, UMI, UTR size).

    Molecules of one UTR that got the same UMI by chance count apart when they
    end at different positions. That matters for bulk libraries, whose UTRs can
    hold more molecules than there are UMIs: with one key per UTR, as in
    :func:`deduplicate_reads`, a UTR of n molecules keeps only about
    M (1 - e^(-n/M)) of them, M = 4^(UMI length).

    Args:
        read_umis: List of UMI strings, one per read.
        read_info: List of parallel lists — ``read_info[0]`` must be barcodes,
            ``read_info[1]`` must be utr_sizes. Additional lists are filtered in
            sync.

    Returns:
        A filtered copy of *read_info* with one entry per (barcode, UMI, UTR
        size), in the original order.
    """
    seen: set[tuple[str, str, int]] = set()
    idx_unique = []
    for idx, key in enumerate(zip(read_info[0], read_umis, read_info[1], strict=True)):
        if key not in seen:
            idx_unique.append(idx)
            seen.add(key)
    return [[element[i] for i in idx_unique] for element in read_info]


def deduplicate_fragments(
    read_names: Sequence[str | None], read_info: list[list[Any]]
) -> list[list[Any]]:
    """Collapse the two mates of a paired-end fragment into one observation.

    For a UMI-less paired-end protocol positioned by fragment, both mates of a
    pair produce the same (barcode, utr_size); keeping both would double every
    count. This keeps the first occurrence of each read name.

    Read names are unique per fragment within a BAM, so no barcode is needed in
    the key — unlike the UMI de-duplicators, where the same UMI may legitimately
    recur across cells.

    Args:
        read_names: Query name of each read, parallel to *read_info*.
        read_info: List of parallel lists (barcodes, sizes, ...) filtered in sync.

    Returns:
        A filtered copy of *read_info* with one entry per read name, in the
        original order.
    """
    seen: set[str | None] = set()
    idx_unique = []
    for idx, name in enumerate(read_names):
        if name not in seen:
            idx_unique.append(idx)
            seen.add(name)
    return [[element[i] for i in idx_unique] for element in read_info]
