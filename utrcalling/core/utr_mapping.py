"""
This module contains functions to get UTR sizes from Pandas DataFrames representing
BED files with UTR regions annotations

"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

# data handling tools
import joblib
import pandas as pd
import pysam

# QOL tools
from tqdm import tqdm as std_tqdm

from utrcalling.core import helpers
from utrcalling.core.helpers import (
    JOBLIB_DEFAULT_BACKEND,
    ensure_mapped_reads_dtypes,
)

# general tools
from utrcalling.core.module_log import module_logger
from utrcalling.core.protocol import Protocol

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
    "wrong_strand",
    "no_aligned_bases",
    "outside_utr",
    "no_barcode",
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
    """

    __slots__ = ("chrom", "end", "end_d", "start", "start_d", "strand")

    def __init__(self, chrom: str, start: int, end: int, strand: str) -> None:
        self.chrom = str(chrom)
        self.start = start
        self.end = end
        self.strand = strand
        # Directional start/end convention:
        # '+' strand: start_d = start, end_d = end
        # '-' strand: start_d = end - 1, end_d = start - 1
        if strand == "+":
            self.start_d = start
            self.end_d = end
        else:
            self.start_d = end - 1
            self.end_d = start - 1


# ---------------------------------------------------------------------------
# Interval processing (picklable top-level function for joblib)
# ---------------------------------------------------------------------------


def _process_interval_batch(
    bam_path: str,
    interval_batch: list[tuple[str, _IntervalData]],
    protocol: Protocol,
    read: str,
    batch_idx: str | None,
    show_progress: bool = False,
) -> tuple[list[str], list[str], list[int], dict[str, int]]:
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
        A tuple of (utr_names, observation_ids, utr_sizes, mapping_stats), where
        mapping_stats counts the alignments at each of MAPPING_STEPS.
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

    # Cache protocol method lookups as local variables
    check_strand = protocol.check_strand_matches
    get_identity = protocol.get_reads_identity
    get_utr_size = protocol.get_utr_size_from_read
    get_obs_id = protocol.get_observation_id
    get_read_pos = protocol.get_read_position
    get_frag_pos = protocol.get_fragment_position
    has_umi = protocol.has_umi
    dedup_strat = protocol.dedup_strategy
    # Hoisted out of the read loop so protocols that do not opt in pay nothing.
    use_fragment = protocol.uses_fragment_position
    clamp_bounds = protocol.clamp_out_of_bounds
    dedup_fragments = dedup_strat == "fragment"

    all_utr_names: list[str] = []
    all_observation_ids: list[str] = []
    all_utr_sizes: list[int] = []

    iterator = (
        tqdm(interval_batch, colour="#ffb700", ascii=" ■", desc="Interval: ")
        if show_progress
        else interval_batch
    )

    with pysam.AlignmentFile(bam_path, "rb") as bam_file:
        for name, interval in iterator:
            # Pre-extract interval fields once per interval
            iv_chrom = interval.chrom
            iv_start = interval.start
            iv_end = interval.end
            iv_strand = interval.strand
            iv_start_d = interval.start_d
            iv_end_d = interval.end_d

            read_barcodes: list[str] = []
            read_umis: list[str] = []
            read_names: list[str | None] = []
            utr_sizes_from_reads: list[int] = []

            try:
                for aln in bam_file.fetch(iv_chrom, iv_start, iv_end):
                    mapping_stats["alignments"] += 1

                    # Fast-path flag check
                    flag = aln.flag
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
                    read_strand = "-" if aln.is_reverse else "+"
                    if not check_strand(read_strand, iv_strand):
                        mapping_stats["wrong_strand"] += 1
                        continue

                    # Position extraction (protocol-controlled)
                    ref_end = aln.reference_end
                    if ref_end is None:  # no aligned bases, so no position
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
                    if has_umi:
                        if not read_umi:
                            mapping_stats["no_umi"] += 1
                            continue
                        read_umis.append(read_umi)

                    utr_size = get_utr_size(read_pos, interval)
                    observation_id = get_obs_id(read_barcode, batch_idx)

                    read_barcodes.append(observation_id)
                    if dedup_fragments:
                        read_names.append(aln.query_name)
                    utr_sizes_from_reads.append(utr_size)
            except ValueError:
                continue

            # Deduplicate or pass through
            if read_barcodes:
                if dedup_fragments:
                    mapped_read_information = deduplicate_fragments(
                        read_names=read_names,
                        read_info=[read_barcodes, utr_sizes_from_reads],
                    )
                elif has_umi and read_umis:
                    if dedup_strat == "keep_max":
                        mapped_read_information = deduplicate_reads_keep_max(
                            read_umis=read_umis,
                            read_info=[read_barcodes, utr_sizes_from_reads],
                        )
                    elif dedup_strat == "position":
                        mapped_read_information = deduplicate_reads_by_position(
                            read_umis=read_umis,
                            read_info=[read_barcodes, utr_sizes_from_reads],
                        )
                    else:
                        mapped_read_information = deduplicate_reads(
                            read_umis=read_umis,
                            read_info=[read_barcodes, utr_sizes_from_reads],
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

    return all_utr_names, all_observation_ids, all_utr_sizes, mapping_stats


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
    for utr in tqdm(utrs, total=len(utr_regions), colour="#ffb700", ascii=" ■", desc="UTR: "):
        intervals[utr.Index] = _IntervalData(utr.chrom, utr.start - 1, utr.end, utr.strand)
    return intervals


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
        settings that decide the molecules (see :func:`mapping_settings`).
    """
    logger = module_logger()
    logger.info("Extracting reads from %s and mapping them to the reference UTR", bam)

    # _IntervalData is already picklable — no conversion needed
    interval_items = list(intervals.items())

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
        for utr_names, obs_ids, utr_sizes, stats in results:
            all_utr_names.extend(utr_names)
            all_observation_ids.extend(obs_ids)
            all_utr_sizes.extend(utr_sizes)
            for step, count in stats.items():
                mapping_stats[step] += count
    else:
        # Sequential path — single batch with progress bar
        all_utr_names, all_observation_ids, all_utr_sizes, mapping_stats = _process_interval_batch(
            bam, interval_items, protocol, read, batch_idx, show_progress=True
        )

    utr_mappings = pd.DataFrame(
        {
            "utr_name": all_utr_names,
            "observation_id": all_observation_ids,
            "utr_size": all_utr_sizes,
        }
    )
    utr_mappings = ensure_mapped_reads_dtypes(utr_mappings)
    utr_mappings.attrs["mapping_summary"] = mapping_stats
    utr_mappings.attrs["mapping_settings"] = mapping_settings(protocol)

    # most performant method to log
    logger.info("Mapping statistics: %s", mapping_stats)
    _warn_about_missing_umis(bam, mapping_stats, protocol)
    if logger.isEnabledFor(logging.DEBUG):
        import psutil

        logger.debug(
            "Size of mapped reads object in bytes: %s \nMemory usage: %s",
            int(utr_mappings.memory_usage(deep=True).sum()),
            psutil.virtual_memory().percent,
        )

    return utr_mappings


def mapping_settings(protocol: Protocol) -> dict[str, str | int]:
    """The settings of *protocol* that decide which molecules the read mappings hold.

    ``dedup_strategy``: how duplicates were removed (``none`` without UMIs or
    fragments); ``umi_length``, for the protocols that take one: the UMIs'
    length in nt, or ``any``.
    """
    settings: dict[str, str | int] = {"dedup_strategy": protocol.deduplication}
    if protocol.takes_umi_length:
        settings["umi_length"] = "any" if protocol.umi_length is None else protocol.umi_length
    return settings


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
