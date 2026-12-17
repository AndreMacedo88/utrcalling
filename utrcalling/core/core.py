"""Core pipeline orchestrator for UTR calling.

Maps RNA-seq reads (single cell or bulk) to UTRs and calls consensus peaks
based on the distribution of molecule sizes.

Pipeline steps (each a thin function calling focused modules):
1. prepare_utr_reference_regions() — parse GTF, extract & merge UTR regions
2. map_aligned_reads() — map BAM reads to UTR intervals (single or multi-BAM)
3. merge_samples_utr_sizes() — merge multiple sample DataFrames
4. merge_utrs_per_feature() — optionally aggregate to gene level
5. filter_mapped_reads() — subset reference, filter UTR sizes, filter barcodes
6. call_peaks() — run peak calling, enrich annotations, build AnnData

Output is a count matrix in AnnData format with cells/samples as obs and
UTR peaks as var.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anndata
import joblib
import pandas as pd
from tqdm import tqdm

from utrcalling.core import (
    anndata_processing,
    barcode_filtering,
    count_matrix,
    helpers,
    process_mapped_reads,
    storage,
    utr_extension,
    utr_mapping,
    utr_reference,
)
from utrcalling.core.errors import InputError, counted, listed
from utrcalling.core.helpers import JOBLIB_DEFAULT_BACKEND
from utrcalling.core.protocol import (
    Protocol,
    ProtocolFiveTenx,
    ProtocolSmartseq3,
    ProtocolTenx,
    ProtocolTruseq,
)
from utrcalling.core.utr_mapping import _IntervalData

if TYPE_CHECKING:
    from utrcalling.core.peak_calling.callers import SizeTransform


def prepare_utr_reference_regions(
    gtf: str,
    feature: str,
    store: bool = False,
    extension: utr_extension.Extension | None = None,
    noncoding: utr_reference.Noncoding | None = None,
    generic_utr_end: str | None = None,
) -> pd.DataFrame:
    """Parse a GTF file and build a non-overlapping UTR reference.

    Reads the UTR features of the GTF, sorts them by chromosome and start
    position, merges the overlapping ones of each strand (see
    utr_reference.merge_regions), and returns a cleaned DataFrame indexed by
    UTR name. With *noncoding*, the end exons of non-coding transcripts join
    the UTR features (see utr_reference.noncoding_ends), and the column
    ``noncoding`` tells their regions. With an extension, each region whose
    distal end is a transcript's end reaches past it (see utr_extension).
    ``attrs["utr_reference"]`` records the settings of both.

    Args:
        gtf: Path to a GTF annotation file (gzipped or plain).
        feature: GTF feature type to extract (e.g., 'three_prime_utr').
        store: If True, save intermediate BED and Parquet files to ./intermediate/.
        extension: How far the regions reach past their annotated ends; None
            for the annotated regions.
        noncoding: Which non-coding transcripts add their end exons; None for
            the UTR features only.
        generic_utr_end: Classify generic UTR rows for this end if requested
            explicitly or the corresponding end-specific feature is absent.

    Returns:
        A DataFrame of merged, non-overlapping UTR regions indexed by utr_name.

    Raises:
        utr_reference.MissingFeatureError: If the GTF has no rows of *feature*
            (nor generic UTR rows, when they are classified). The message
            names the --feature that fits the GTF, if one does.
        InputError: If the GTF file is missing or is not a GTF file, its
            UTR rows lack gene_id or transcript_id, or it has no exon rows
            for *extension* or *noncoding*.
    """
    from utrcalling.core import generic_utr

    generic = feature.casefold() == "utr"
    use_generic = generic or feature == f"{generic_utr_end}_utr"
    settings: dict[str, Any] = {}
    utr = pd.DataFrame() if generic else utr_reference.read_gtf(gtf, feature)
    if utr.empty and use_generic:
        utr, settings = generic_utr.classify(gtf, generic_utr_end or "")
    if utr.empty:
        raise utr_reference.MissingFeatureError(
            utr_reference.missing_feature_message(
                gtf, feature, generic_utr_end if use_generic else None
            )
        )
    missing = {"gene_id", "transcript_id"}.difference(utr.columns)
    if missing:
        if utr_reference.looks_like_gff3(gtf):
            raise InputError(f"{gtf} {utr_reference.GFF3_ADVICE}.")
        raise InputError(
            f"The {feature} rows of {gtf} have no {' or '.join(sorted(missing))} attribute, "
            "which utrcalling needs to tell genes and transcripts apart: give a GTF file "
            "that has them, as Ensembl's and GENCODE's do."
        )
    if "gene_name" not in utr:
        utr["gene_name"] = utr["gene_id"]
    exons = None
    if extension is not None or noncoding is not None:
        exons = utr_reference.read_exons(gtf, transcripts=noncoding is not None)
        if exons.empty:
            given = [
                option
                for option, used in (
                    ("--extend-utrs", extension is not None),
                    ("--include-noncoding", noncoding is not None),
                )
                if used
            ]
            needs, these = ("need", "these options") if len(given) > 1 else ("needs", "it")
            raise InputError(
                f"{' and '.join(given)} {needs} the exon rows of the GTF file, and {gtf} has "
                f"none: give a GTF file with exons, or leave {these} out."
            )
    if noncoding is not None:
        ends = utr_reference.noncoding_ends(exons, utr, noncoding)
        utr = pd.concat([utr, ends], ignore_index=True)
    # The UTRs of the GTF file, by chromosome and start, as merging needs them.
    utr = utr.sort_values(by=["seqname", "start"])
    annotations = ["gene_id", "score", "strand", "transcript_id", "gene_name"]
    ann_cols, _ = utr_reference.prepare_annotations_index(annotations)
    utr_regions = utr[ann_cols]
    utr_reduced = utr_reference.merge_regions(utr_regions)
    utr_reduced["start"] = utr_reduced["start"].astype(int)
    utr_reduced["end"] = utr_reduced["end"].astype(int)
    utr_reduced = utr_reference.generate_utr_name(utr_reduced)
    utr_reduced = utr_reference.correct_column_names(utr_reduced)
    utr_reduced.chrom = utr_reduced.chrom.astype(str)
    if noncoding is not None:
        noncoding_genes = set(ends["gene_id"])
        utr_reduced["noncoding"] = [
            all(gene in noncoding_genes for gene in str(name).split(","))
            for name in utr_reduced["name"]
        ]
        settings |= noncoding.settings()
    if extension is not None:
        utr_reduced = utr_extension.extend_regions(utr_reduced, utr, exons, extension)
        settings = extension.settings() | settings
    if settings:
        utr_reduced.attrs["utr_reference"] = settings

    if store:
        storage.store_utr_reference(utr_regions, utr_reduced)
    return utr_reduced


def _resolve_batch_idx(alignment: str, protocol: Protocol) -> str | None:
    """Resolve the batch index for a single BAM file.

    Args:
        alignment: Path to a BAM file.
        protocol: A Protocol instance with sample_idx mapping.

    Returns:
        The batch index string, or None if no batch suffixing is needed.
    """
    if protocol.sample_idx is not None:
        return protocol.sample_idx.get(alignment)
    if (
        protocol.label_batches
        and protocol.batches_range is not None
        and (
            not protocol._reads_have_batch_suffix
            or (
                isinstance(protocol, (ProtocolTenx, ProtocolFiveTenx))
                and len(set(protocol.batches_range)) == 1
                and str(next(iter(protocol.batches_range))) != "1"
            )
        )
    ):
        return str(next(iter(protocol.batches_range)))
    return None


def _map_single_bam(
    alignment: str,
    intervals: dict[str, _IntervalData],
    protocol: Protocol,
    batch_idx: str | None = None,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Map reads from a single BAM file to UTR intervals.

    Args:
        alignment: Path to a BAM file.
        intervals: Dict of {utr_name: _IntervalData}.
        protocol: A Protocol instance.
        batch_idx: Optional batch index for observation ID suffixing.
        n_jobs: Worker process count for the inner interval-batch parallelism.

    Returns:
        A flat DataFrame of (utr_name, observation_id, utr_size) rows.
    """
    return utr_mapping.map_reads_to_utr(
        alignment,
        intervals,
        read=protocol.read_in_pair,
        protocol=protocol,
        batch_idx=batch_idx,
        n_jobs=n_jobs,
    )


def _map_multiple_bams(
    alignments: list[str],
    intervals: dict[str, _IntervalData],
    protocol: Protocol,
    n_jobs: int | None = None,
) -> list[pd.DataFrame]:
    """Map reads from multiple BAM files in parallel via joblib.

    Args:
        alignments: List of BAM file paths.
        intervals: Dict of {utr_name: _IntervalData}.
        protocol: A Protocol instance.
        n_jobs: Outer-level worker count (one BAM per worker). Inner per-BAM
            parallelism is disabled to avoid nested joblib pools.

    Returns:
        List of flat DataFrames, one per BAM file.
    """
    if protocol.sample_idx is not None:  # set together with sample_names
        batch_indices = [protocol.sample_idx[a] for a in alignments]
    elif (
        isinstance(protocol, (ProtocolTenx, ProtocolFiveTenx))
        and protocol.label_batches
        and protocol.batches_range is not None
        and protocol.annotations.columns.str.contains("sample_id", case=False, regex=False).any()
    ):
        # One row per cell. Collapse the sample-to-batch map before matching
        # filenames, so this is independent of BAM order and cell count.
        samples = protocol.annotations[protocol._get_sample_column()].astype(str)
        pairs = set(zip(samples, protocol.batches_range, strict=True))
        labels = {
            path: [batch for sample, batch in pairs if helpers.sample_in_path(sample, path)]
            for path in alignments
        }
        unmatched = next((path for path, found in labels.items() if len(found) != 1), None)
        if unmatched is not None:
            raise InputError(
                f"{unmatched} matches {counted(len(labels[unmatched]), 'sample')} of the "
                "annotations file, and -L needs one, to label its cells with the sample's "
                "batch: name each 10x BAM file (or its folder) after one sample_id, whose "
                "cells share one batch."
            )
        batches = [labels[path][0] for path in alignments]
        shared = [
            path
            for path, batch in zip(alignments, batches, strict=True)
            if batches.count(batch) > 1
        ]
        if shared:
            raise InputError(
                f"The BAM files {listed(shared)} share the batch {labels[shared[0]][0]} in the "
                "annotations file: to label the cells with -L, give each sample a batch of "
                "its own."
            )
        if len(pairs) != len(alignments):
            raise InputError(
                f"The annotations file has {counted(len(pairs), 'sample')} (sample_id and "
                f"batch) for {counted(len(alignments), 'BAM file')}: give a BAM file for each "
                "sample, or leave the others out of the file."
            )
        batch_indices = [labels[path][0] for path in alignments]
    elif protocol.label_batches and protocol.batches_range is not None:
        batch_indices = [str(val) for val in dict.fromkeys(protocol.batches_range)]
        if len(batch_indices) != len(alignments):
            raise InputError(
                f"The annotations file has {counted(len(batch_indices), 'batch', 'batches')} "
                f"for {counted(len(alignments), 'BAM file')}: to label the cells with -L, give a BAM file "
                "per batch, in the order the batches first appear in the file, or add a "
                "sample_id column that names each BAM file's sample."
            )
    else:
        batch_indices = [str(i + 1) for i in range(len(alignments))]

    try:
        return joblib.Parallel(
            n_jobs=helpers.resolve_n_jobs(n_jobs), backend=JOBLIB_DEFAULT_BACKEND
        )(
            joblib.delayed(utr_mapping.map_reads_to_utr)(
                alignment,
                intervals,
                read=protocol.read_in_pair,
                protocol=protocol,
                batch_idx=bidx,
                parallel=False,
            )
            for alignment, bidx in tqdm(
                zip(alignments, batch_indices, strict=True), colour="#ffb700", ascii=" ■"
            )
        )
    finally:
        helpers.shutdown_joblib_pool()


def mapping_contract(reference: pd.DataFrame, protocol: Protocol) -> str:
    """Identify compatible reference coordinates, read chemistry and cell selection."""
    reference_columns = ["chrom", "start", "end", "strand"]
    if isinstance(protocol, ProtocolTruseq):
        # Gene identity determines how fragments spanning blocks are assigned.
        reference_columns.append("name")
    fields = reference[reference_columns].astype(str).sort_index()
    digest = hashlib.sha256(pd.util.hash_pandas_object(fields).to_numpy().tobytes())
    for item in (
        type(protocol).__name__,
        str(protocol.label_batches),
        str(reference.attrs.get("utr_reference", {})),
    ):
        digest.update(item.encode())
    if protocol.barcode_whitelist is not None:
        digest.update("\n".join(sorted(protocol.barcode_whitelist)).encode())
        # A set of barcode keys alone cannot detect two exchanged sample IDs.
        # Ignore row order and covariates that play no part in assigning reads.
        if protocol.annotations.columns.str.contains("sample_id", case=False, regex=False).any():
            columns = [protocol.barcode_column_name, protocol._get_sample_column()]
            identities = protocol.annotations[columns].astype(str)
            hashes = pd.util.hash_pandas_object(identities, index=False).to_numpy(copy=True)
            hashes.sort()
            digest.update(hashes.tobytes())
    return digest.hexdigest()


def _stamp(frame: pd.DataFrame, path: str, contract: str, protocol: Protocol) -> None:
    """Carry the contributing library through saved and merged intermediates."""
    frame.attrs["sources"] = [hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()]
    frame.attrs["mapping_contract"] = contract
    frame.attrs["strandedness"] = protocol.strandedness


def map_aligned_reads(
    alignments: str | list[str],
    utr_regions: pd.DataFrame,
    protocol: Protocol,
    store: bool = False,
    n_jobs: int | None = None,
) -> pd.DataFrame | list[pd.DataFrame]:
    """Map BAM-aligned reads to UTR intervals and deduplicate by UMI.

    For multiple BAM files, parallelizes across samples using joblib. Each BAM
    produces a flat DataFrame of (utr_name, observation_id, utr_size) rows.

    Args:
        alignments: Path to a single BAM file, or a list of BAM file paths.
        utr_regions: UTR reference DataFrame (from prepare_utr_reference_regions).
        protocol: A Protocol instance defining read parsing and identity extraction.
        store: If True, save per-sample Parquet files to ./intermediate/.
        n_jobs: Worker process count. ``None`` falls back to JOBLIB_DEFAULT_N_JOBS.

    Returns:
        A single flat DataFrame (one BAM) or list of flat DataFrames (multiple BAMs).

    Raises:
        InputError: If a BAM file is missing, not a BAM file, without an index,
            or without any chromosome of the UTRs (before any is mapped).
    """
    paths = list(alignments) if isinstance(alignments, (list, tuple)) else [alignments]
    utr_mapping.check_alignments(paths, set(utr_regions["chrom"].astype(str)))
    intervals = utr_mapping.generate_utr_intervals(utr_regions)

    if isinstance(alignments, (list, tuple)) and len(alignments) > 1:
        read_mappings = _map_multiple_bams(alignments, intervals, protocol, n_jobs=n_jobs)
        if store:
            contract = mapping_contract(utr_regions, protocol)
            for frame, path in zip(read_mappings, alignments, strict=True):
                _stamp(frame, path, contract, protocol)
            storage.store_read_mappings_multi(read_mappings)
    else:
        if isinstance(alignments, (list, tuple)):
            alignments = alignments[0]
        batch_idx = _resolve_batch_idx(alignments, protocol)
        read_mappings = _map_single_bam(alignments, intervals, protocol, batch_idx, n_jobs=n_jobs)
        if store:
            _stamp(read_mappings, alignments, mapping_contract(utr_regions, protocol), protocol)
            storage.store_read_mappings_single(read_mappings)

    return read_mappings


def merge_samples_utr_sizes(
    utr_sizes_counts: list[pd.DataFrame],
    protocol: Protocol,
    store: bool = False,
) -> pd.DataFrame:
    """Merge flat DataFrames from multiple BAM samples into one.

    Delegates to process_mapped_reads.merge_samples_utr_sizes using the
    protocol's merge_method ('union' or 'intersection').

    Args:
        utr_sizes_counts: List of flat DataFrames, one per sample.
        protocol: A Protocol instance with a merge_method attribute.
        store: If True, save the merged Parquet file to ./intermediate/.

    Returns:
        A single merged flat DataFrame. If every sample's ``attrs`` has a
        ``mapping_summary`` (see utr_mapping.map_reads_to_utr), its
        ``attrs["mapping_summary"]`` sums them.
    """
    summaries = [frame.attrs.get("mapping_summary") for frame in utr_sizes_counts]
    merged = process_mapped_reads.merge_samples_utr_sizes(
        utr_sizes_counts,
        method=protocol.merge_method,
    )
    merged.attrs = {}
    if "sources" in utr_sizes_counts[0].attrs:
        merged.attrs.update(utr_sizes_counts[0].attrs)
        merged.attrs.pop("umi_error_model", None)
        merged.attrs["sources"] = [
            source for frame in utr_sizes_counts for source in frame.attrs["sources"]
        ]
        merged.attrs["merged"] = protocol.merge_method
    if "input_number" in merged:
        merged.attrs["input_count"] = len(utr_sizes_counts)
    if all(summaries):
        merged.attrs["mapping_summary"] = {
            step: sum(summary[step] for summary in summaries) for step in summaries[0]
        }
    if store:
        storage.store_merged_counts(merged, protocol.merge_method)
    return merged


def merge_utrs_per_feature(
    utr_regions: pd.DataFrame,
    read_mappings: pd.DataFrame,
    level: str = "UTR",
    utr_end: str = "three_prime",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Optionally merge per-UTR data up to gene level.

    When level='gene', UTR regions belonging to the same gene are merged and
    UTR sizes are offset-adjusted so they represent position within the full
    gene UTR span.

    Args:
        utr_regions: UTR reference DataFrame indexed by utr_name.
        read_mappings: Flat DataFrame of (utr_name, observation_id, utr_size) rows.
        level: Aggregation level — 'UTR' (no-op) or 'gene'.

    Returns:
        A (utr_regions, read_mappings) tuple, potentially merged to gene level.
    """
    if level.lower() == "gene":
        return process_mapped_reads.merge_utrs_per_gene(
            utr_regions=utr_regions, read_mappings=read_mappings, utr_end=utr_end
        )
    if level.lower() == "utr":
        return utr_regions, read_mappings
    raise ValueError(f"Summarization level {level!r} is not 'UTR' or 'gene'.")


def filter_mapped_reads(
    utr_sizes_counts: pd.DataFrame,
    utr_reference_regions: pd.DataFrame,
    protocol: Protocol,
    summary: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter mapped reads and subset the UTR reference before peak calling.

    Applies three preparation steps:
    1. Subset the UTR reference to only UTRs present in the read data.
    2. Filter out UTR sizes below the threshold.
    3. Optionally filter barcodes against a whitelist (memory-aware).

    Args:
        utr_sizes_counts: Flat DataFrame of (utr_name, observation_id, utr_size) rows.
        utr_reference_regions: Full UTR reference DataFrame.
        protocol: A Protocol instance with filtering config.
        summary: If given, the molecules left after each filter are added to it,
            as ``molecules_after_size_filter`` and ``molecules_in_cell_list``.

    Returns:
        A (filtered_reads, utr_reference_subset) tuple.
    """
    utr_reference_subset = utr_reference.subset_reference_data(
        utr_sizes_counts, utr_reference_regions
    )
    filtered = protocol.filter_utr_sizes(utr_sizes_counts, threshold=1)
    after_size_filter = len(filtered)
    if protocol.barcode_whitelist is not None and (
        protocol._reads_have_batch_suffix or isinstance(protocol, ProtocolSmartseq3)
    ):
        filtered = filtered[filtered["observation_id"].isin(protocol.barcode_whitelist)]
    elif protocol.barcode_whitelist is not None:
        filtered = barcode_filtering.filter_barcodes_memory_aware(
            filtered, protocol.barcode_whitelist
        )
    if summary is not None:
        summary["molecules_after_size_filter"] = after_size_filter
        summary["molecules_in_cell_list"] = len(filtered)
    return filtered, utr_reference_subset


def build_count_matrix(
    filtered_reads: pd.DataFrame,
    utr_reference_subset: pd.DataFrame,
    protocol: Protocol,
    store: bool = False,
    size_transform: SizeTransform | None = None,
    n_jobs: int | None = None,
) -> anndata.AnnData:
    """Build a sparse AnnData count matrix from filtered reads.

    Groups molecules by UTR, optionally transforms sizes via ``size_transform``,
    enriches var with reference annotations, and returns an AnnData object.

    Args:
        filtered_reads: Filtered flat DataFrame (utr_name, observation_id, utr_size).
        utr_reference_subset: Subsetted UTR reference for annotation enrichment.
        protocol: Protocol instance (for annotations, barcode config).
        store: If True, save intermediates to ./intermediate/.
        size_transform: Optional function to transform UTR sizes per group.
            None -> raw sizes. E.g., pc.get_caller("kde", bandwidth=12) for KDE peaks.
        n_jobs: Worker process count for the per-UTR parallel loop. ``None``
            falls back to JOBLIB_DEFAULT_N_JOBS.

    Returns:
        An AnnData object with cells/samples as obs and UTR peaks as var.
    """
    result = count_matrix.generate_counts_and_anno(
        filtered_reads,
        protocol=protocol,
        size_transform=size_transform,
        n_jobs=n_jobs,
    )
    peaks_count_matrix = result.count_matrix
    peaks_var = result.peaks_var
    peaks_obs = result.peaks_obs

    peaks_var = count_matrix.add_to_peaks_var(peaks_var, utr_reference_subset)
    peaks_var = utr_extension.mark_sites(peaks_var)
    peaks_var.index = anndata_processing.site_names(peaks_var)

    if store:
        storage.store_peak_calling_results(
            peaks_count_matrix,
            peaks_var,
            peaks_obs,
            utr_reference_subset,
            protocol.merge_method,
        )

    return count_matrix.generate_count_matrix_anndata(
        count_matrix=peaks_count_matrix, var=peaks_var, obs=peaks_obs
    )


def call_peaks(
    filtered_reads: pd.DataFrame,
    utr_reference_subset: pd.DataFrame,
    protocol: Protocol,
    store: bool = False,
    n_jobs: int | None = None,
) -> anndata.AnnData:
    """Call consensus UTR peaks and build a sparse AnnData count matrix.

    Convenience wrapper around build_count_matrix() that uses the protocol's
    configured peak calling function as the size transform.

    Args:
        filtered_reads: Filtered flat DataFrame (from filter_mapped_reads).
        utr_reference_subset: Subsetted UTR reference (from filter_mapped_reads).
        protocol: A Protocol instance with peak calling config.
        store: If True, save intermediate files to ./intermediate/.
        n_jobs: Worker process count for the per-UTR parallel loop. ``None``
            falls back to JOBLIB_DEFAULT_N_JOBS.

    Returns:
        An AnnData object with cells/samples as obs and UTR peaks as var.
    """
    return build_count_matrix(
        filtered_reads,
        utr_reference_subset,
        protocol,
        store,
        size_transform=protocol.peak_calling,
        n_jobs=n_jobs,
    )
