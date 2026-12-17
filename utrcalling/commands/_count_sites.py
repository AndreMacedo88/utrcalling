"""The second half of the pipeline, from read mappings to count matrices: `run` and `count`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import anndata
    import pandas as pd

    from utrcalling.core.peak_calling.settings import Bandwidth
    from utrcalling.core.protocol import Protocol


def count_sites(
    read_mappings: pd.DataFrame | list[pd.DataFrame],
    utr_reference_regions: pd.DataFrame,
    protocol_: Protocol,
    *,
    inputs: Sequence[str],
    summarization_level: str,
    raw_sizes: bool,
    kde_bandwidth: Bandwidth,
    kde_kernels: Sequence[str] = ("gaussian",),
    peak_caller: str = "kde",
    candidates: Sequence[Bandwidth] | None = None,
    scores: Sequence[str] | None = None,
    genome: str | None = None,
    known_sites: str | None = None,
    out: str,
    store_intermediate: bool,
    cores: int | None,
    settings: dict[str, Any],
) -> None:
    """Merge the samples' read mappings, filter them and write the count matrices.

    Writes the sites (KDE peaks) to *out*. With *raw_sizes*, writes the raw UTR
    sizes to *out* and the peaks to ``<out stem>_kde.h5ad``. Each matrix records
    how it was made (see core.provenance), with *settings*, how the reads were
    deduplicated (see core.utr_mapping.mapping_settings), the mapping summary
    (see core.qc.mapping_summary), which also goes to
    ``<out stem>_mapping_summary.tsv``, and, with the UMI error correction, its
    model for each input (see core.qc.umi_error_models).

    Args:
        read_mappings: One table of read mappings per input, or one table.
        utr_reference_regions: The UTR reference the reads were mapped to.
        protocol_: The protocol the reads were mapped with.
        inputs: The input files of the read mappings, for the mapping summary.
        summarization_level: ``utr``, or ``gene`` to join the UTRs of each gene.
        raw_sizes: Whether to write the raw sizes too.
        kde_bandwidth: Bandwidth of the KDE that calls the peaks: a number of
            nt, or a rule, whose value for each UTR goes to the sites'
            ``bandwidth`` column; or ``optimize``, to choose the best of
            *candidates* with each of *kde_kernels* by their *scores* (see
            commands._optimize), written to ``<out stem>_bandwidth_scores.tsv``.
        kde_kernels: Kernel of the KDE that calls the peaks; several only with
            ``optimize``, which chooses among them.
        peak_caller: The peak caller's name (see peak_calling.callers).
        candidates: The bandwidths that ``optimize`` chooses from; by default
            those of the UTR end (settings.CANDIDATE_BANDWIDTHS).
        scores: The scores of ``optimize``; the first chooses. By default, that
            of the UTR end.
        genome: Genome FASTA, for ``optimize`` with the pas or initiator score.
        known_sites: BED file of known sites, for the known-sites score.
        out: Path of the count matrix (.h5ad).
        store_intermediate: Whether to store intermediate files in ./intermediate/.
        cores: Maximum number of worker processes.
        settings: The command's settings to record, such as its protocol.
    """
    import numpy as np

    from utrcalling.commands import _optimize
    from utrcalling.core import core, count_matrix, qc, storage, utr_extension
    from utrcalling.core.errors import SettingsError, listed
    from utrcalling.core.module_log import module_logger
    from utrcalling.core.peak_calling.callers import get_caller
    from utrcalling.core.peak_calling.settings import OPTIMIZE
    from utrcalling.core.protocol import (
        ProtocolStandardSmartseq3,
        ProtocolStandardTenx3,
        ProtocolTruseq,
    )

    logger = module_logger()
    reference_settings = _reference_settings(utr_reference_regions, protocol_)
    frames = read_mappings if isinstance(read_mappings, list) else [read_mappings]
    sources = [source for frame in frames for source in frame.attrs.get("sources", [])]
    if len(sources) != len(set(sources)):
        raise SettingsError(
            "The read mappings hold the same BAM file's mappings more than once: give each "
            "BAM file's mappings once."
        )
    merge_methods = sorted(
        {str(frame.attrs["merged"]) for frame in frames if "merged" in frame.attrs}
    )
    if merge_methods and (len(frames) != 1 or merge_methods != [protocol_.merge_method]):
        raise SettingsError(
            "Give merged read mappings alone, with the --batch-merge-method that merged "
            f"them ({listed(merge_methods)})."
        )
    if sources:
        expected_contract = core.mapping_contract(utr_reference_regions, protocol_)
        if any(frame.attrs.get("mapping_contract") != expected_contract for frame in frames):
            raise SettingsError(
                "The read mappings were made with another UTR reference, protocol, cell list "
                "or sample assignment: give count the UTR reference, -p and -v, -L and the "
                "annotations file that map-reads had, or map the reads again."
            )
    # Older corrected files may have no source manifest or algorithm ID.
    # Never label their molecules with another file's correction settings.
    if any(
        frame.attrs.get("mapping_settings") != frames[0].attrs.get("mapping_settings")
        or frame.attrs.get("strandedness") != frames[0].attrs.get("strandedness")
        for frame in frames
    ):
        raise SettingsError(
            "The read mappings differ in duplicate removal, UMI error correction or "
            "strandedness: map all the BAM files with the same settings."
        )
    # Stored read mappings carry their mapping summary too (pandas 2.1 or later).
    mapped = [frame.attrs.get("mapping_summary", {"molecules": len(frame)}) for frame in frames]
    umi_error_models = [frame.attrs.get("umi_error_model") for frame in frames]
    if len(frames) > 1:
        if protocol_.merge_method == "intersection":
            frames = [frame.assign(input_number=np.int32(i)) for i, frame in enumerate(frames)]
        read_mappings = core.merge_samples_utr_sizes(
            utr_sizes_counts=frames, protocol=protocol_, store=store_intermediate
        )
    else:
        read_mappings = frames[0]
    merged = len(read_mappings)
    expected = read_mappings.attrs.get("input_count", len(frames))
    # The UTRs' extensions (--extend-utrs) stop where the read ends of all the
    # inputs stop continuing the UTRs' ends, unless they count every end.
    gap = reference_settings.get("extension_gap")
    if isinstance(gap, int):
        if protocol_.barcode_whitelist is not None:
            read_mappings = read_mappings[
                read_mappings["observation_id"].isin(protocol_.barcode_whitelist)
            ]
        read_mappings, utr_reference_regions = utr_extension.stop_at_ends(
            read_mappings,
            utr_reference_regions,
            protocol_.utr_end,
            gap,
            clamp=protocol_.clamp_out_of_bounds,
        )
    if summarization_level.lower() != "utr":
        logger.info(f"Collapsing UTR size information to {summarization_level}-level")
        utr_reference_regions, read_mappings = core.merge_utrs_per_feature(
            utr_regions=utr_reference_regions,
            read_mappings=read_mappings,
            level=summarization_level,
            utr_end=protocol_.utr_end,
        )
    if "input_number" in read_mappings:
        # A local size of 0 or 1 can be a valid gene-level endpoint in a
        # later block. Apply the same size rule as counting, on the same axis.
        eligible = protocol_.filter_utr_sizes(read_mappings)
        if protocol_.barcode_whitelist is not None:
            eligible = eligible[eligible["observation_id"].isin(protocol_.barcode_whitelist)]
        block = "source_utr" if "source_utr" in eligible else "utr_name"
        presence = eligible.groupby(block, observed=True)["input_number"].nunique()
        read_mappings = eligible[eligible[block].isin(presence.index[presence == expected])].drop(
            columns=["input_number", "source_utr"], errors="ignore"
        )
    counting = {"molecules_after_merge": len(read_mappings)}
    if isinstance(gap, int):
        counting = {
            "molecules_after_merge": merged,
            "molecules_after_extension_stop": len(read_mappings),
        }

    logger.info("Filtering mapped reads")
    filtered_reads, utr_reference_subset = core.filter_mapped_reads(
        utr_sizes_counts=read_mappings,
        utr_reference_regions=utr_reference_regions,
        protocol=protocol_,
        summary=counting,
    )
    out_stem = str(Path(out).with_suffix(""))
    settings = settings | {
        # How the reads were deduplicated: stored read mappings carry it too.
        **frames[0].attrs.get("mapping_settings", {}),
        "summarization_level": summarization_level.lower(),
        # Which end of the UTR its sizes count from: the 5' end for 3' UTRs.
        "utr_end": protocol_.utr_end,
    }
    if all(model is not None for model in umi_error_models):  # the UMI error correction was on
        settings["umi_error_model"] = qc.umi_error_models(inputs, umi_error_models)
    settings |= reference_settings
    if isinstance(protocol_, (ProtocolTruseq, ProtocolStandardSmartseq3, ProtocolStandardTenx3)):
        settings["site_evidence"] = "fragment_end"
        logger.warning(
            "The sites of this protocol are where aligned fragments end, near the RNA "
            "ends but not at them: confirm them with data that capture the RNA ends "
            "before you read them as cleavage or start sites."
        )
    if protocol_.barcode_whitelist is not None:
        logger.info(
            "Retained %s of %s listed observations",
            filtered_reads["observation_id"].nunique(),
            len(protocol_.barcode_whitelist),
        )

    def add_mapping_summary(adata: anndata.AnnData) -> None:
        """Count the molecules of the first matrix: raw sizes and peaks have the same."""
        counting["molecules_counted"] = int(adata.X.sum())
        summary = qc.mapping_summary(inputs, mapped, counting)
        storage.write_table(summary, f"{out_stem}_mapping_summary.tsv")
        logger.info("Mapping summary: %s", summary.loc["total"].to_dict())
        settings["mapping_summary"] = summary

    raw_anndata = None
    if raw_sizes or kde_bandwidth == OPTIMIZE:
        logger.info("Building raw sizes count matrix")
        raw_anndata = core.build_count_matrix(
            filtered_reads=filtered_reads,
            utr_reference_subset=utr_reference_subset,
            protocol=protocol_,
            store=store_intermediate and raw_sizes,
            n_jobs=cores,
        )
        add_mapping_summary(raw_anndata)

    kde_kernel = kde_kernels[0]
    peak_calling: dict[str, Any] = {}
    if kde_bandwidth == OPTIMIZE:
        # run and count check the scores' files first; the raw sizes are built above.
        kde_kernel, kde_bandwidth, peak_calling["bandwidth_scores"] = _optimize.choose(
            cast("anndata.AnnData", raw_anndata),
            candidates=candidates,
            kernels=kde_kernels,
            scores=scores,
            genome=genome,
            known_sites=known_sites,
            utr_end=settings["utr_end"],
            method=peak_caller,
            cores=cores,
            scores_path=f"{out_stem}_bandwidth_scores.tsv",
        )
    peak_calling |= {"peak_caller": peak_caller, "kernel": kde_kernel, "bandwidth": kde_bandwidth}
    if raw_anndata is not None and raw_sizes:
        _write(raw_anndata, out, matrix="raw_sizes", **settings)
    del raw_anndata  # free memory before the KDE pass

    logger.info("Calling peaks from filtered data")
    peaks = core.build_count_matrix(
        filtered_reads=filtered_reads,
        utr_reference_subset=utr_reference_subset,
        protocol=protocol_,
        store=store_intermediate and not raw_sizes,
        size_transform=get_caller(peak_caller, bandwidth=kde_bandwidth, kernel=kde_kernel),
        n_jobs=cores,
    )
    if "molecules_counted" not in counting:  # no raw sizes counted them
        add_mapping_summary(peaks)
    if isinstance(kde_bandwidth, str):  # a rule: each site gets its UTR's bandwidth
        per_utr = count_matrix.utr_bandwidths(filtered_reads, kde_bandwidth)
        peaks.var["bandwidth"] = peaks.var["utr_name"].map(per_utr).to_numpy(np.float64)
    peaks_out = f"{out_stem}_kde.h5ad" if raw_sizes else out
    _write(peaks, peaks_out, matrix="peaks", **peak_calling, **settings)
    logger.info(f"Wrote KDE peaks to {peaks_out}")


def _reference_settings(reference: pd.DataFrame, protocol_: Protocol) -> dict[str, Any]:
    """How the UTR reference was made (--extend-utrs, --include-noncoding), for these reads.

    Raises:
        SettingsError: If the reference was made for the other end of the UTRs
            than the protocol's reads mark.
    """
    from utrcalling.core import utr_extension
    from utrcalling.core.errors import SettingsError
    from utrcalling.core.module_log import module_logger

    settings = dict(reference.attrs.get("utr_reference", {}))
    if "extension" in reference.columns and "extension_gap" not in settings:
        # pandas before 2.1 drops the attrs of the parquet files it reads.
        module_logger().warning(
            "The UTR reference reaches past the annotated UTRs (--extend-utrs), but its "
            "settings were lost when it was stored: the extensions stop where the read "
            "ends stop, with a gap of %s nt.",
            utr_extension.DEFAULT_GAP,
        )
        settings["extension_gap"] = utr_extension.DEFAULT_GAP
    if settings.get("utr_end", protocol_.utr_end) != protocol_.utr_end:
        raise SettingsError(
            f"The UTR reference was made for reads that mark the UTRs' "
            f"{settings['utr_end'].replace('_', ' ')} end, and {type(protocol_).__name__} "
            f"reads mark their {protocol_.utr_end.replace('_', ' ')} end: give count the "
            "protocol that map-reads was given."
        )
    return settings


def _write(adata: anndata.AnnData, path: str, **record: Any) -> None:
    """Log the matrix's size, record how it was made, and write it."""
    from utrcalling.core import helpers, provenance, storage

    helpers.log_metrics_anndata(adata)
    provenance.record(adata, **record)
    storage.write_anndata(adata, path)
