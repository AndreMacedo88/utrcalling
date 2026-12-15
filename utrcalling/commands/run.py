"""`utrcalling run`: the whole pipeline, from aligned reads to UTR site counts."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from cyclopts import Parameter

from utrcalling.commands.options import (
    INPUTS,
    OUTPUT,
    PEAK_CALLING,
    Alignments,
    AnnotationsFile,
    BatchMergeMethod,
    CandidateBandwidths,
    Cores,
    DedupStrategy,
    ExtendUtrs,
    ExtensionGap,
    Feature,
    Genome,
    IncludeNoncoding,
    KdeBandwidth,
    KdeKernels,
    KnownSites,
    LabelBatches,
    LogLevel,
    NoLogFile,
    NoncodingBiotypes,
    Out,
    PeakCaller,
    ProtocolPlatform,
    ProtocolVersion,
    RawSizes,
    Scores,
    StoreIntermediate,
    Strandedness,
    SummarizationLevel,
    UmiErrorCorrection,
    UmiLength,
    create_protocol,
    noncoding_ends,
    selected_feature,
    umi_settings,
    utr_extension,
)


def run(
    utr_annotation: Annotated[str, Parameter(group=INPUTS)],
    *,
    alignments: Alignments,
    annotations_file: AnnotationsFile,
    feature: Feature | None = None,
    extend_utrs: ExtendUtrs = 0,
    extension_gap: ExtensionGap = None,
    include_noncoding: IncludeNoncoding = False,
    noncoding_biotypes: NoncodingBiotypes = None,
    protocol_platform: ProtocolPlatform = "10x",
    protocol_version: ProtocolVersion = 3,
    strandedness: Strandedness = None,
    umi_length: UmiLength = None,
    dedup_strategy: DedupStrategy = None,
    umi_error_correction: UmiErrorCorrection = False,
    label_batches: LabelBatches = None,
    batch_merge_method: BatchMergeMethod = None,
    summarization_level: SummarizationLevel = "utr",
    raw_sizes: RawSizes = False,
    kde_bandwidth: KdeBandwidth = 12,
    kde_kernel: Annotated[KdeKernels, Parameter(group=PEAK_CALLING)] = ("gaussian",),
    peak_caller: Annotated[PeakCaller, Parameter(group=PEAK_CALLING)] = "kde",
    candidates: Annotated[CandidateBandwidths, Parameter(group=PEAK_CALLING)] = None,
    scores: Annotated[Scores, Parameter(group=PEAK_CALLING)] = None,
    genome: Annotated[Genome, Parameter(group=PEAK_CALLING)] = None,
    known_sites: Annotated[KnownSites, Parameter(group=PEAK_CALLING)] = None,
    out: Out = "UTR_results.h5ad",
    store_intermediate: StoreIntermediate = False,
    log_level: LogLevel = "info",
    no_log_file: NoLogFile = False,
    cores: Annotated[Cores, Parameter(group=OUTPUT)] = None,
) -> None:
    """Run the whole pipeline: count the molecules at each UTR site, per cell or sample.

    Maps the reads of the BAM files to the UTRs of the GTF annotation, measures
    each molecule's UTR size, and collapses the sizes of each UTR into sites
    (peaks). Writes a cells (or samples) x sites count matrix.

    For example:

        utrcalling run mus_musculus.gtf -a wt.bam ko.bam -A experiment.csv -o counts.h5ad

    Args:
        utr_annotation: GTF file with the genome annotation (plain or gzipped).
    """

    from utrcalling.commands import _optimize
    from utrcalling.commands._count_sites import count_sites
    from utrcalling.core import core, protocol
    from utrcalling.core.module_log import module_logger
    from utrcalling.core.peak_calling.settings import OPTIMIZE

    optimize = kde_bandwidth == OPTIMIZE
    _optimize.check_kernels(kde_kernel, optimize)
    if optimize:  # before the hours of mapping
        _optimize.check(
            utr_end=protocol.protocol_class(protocol_platform, int(protocol_version)).utr_end,
            scores=scores,
            genome=genome,
            known_sites=known_sites,
            summarization_level=summarization_level,
        )

    # Set up logging
    store_log = not no_log_file
    log_dir = Path(out).resolve().parent if store_log else None
    logger = module_logger(disable=False, store_log=store_log, log_dir=log_dir, level=log_level)
    for arg, value in locals().items():
        logger.info(f"║ Argument {arg}: {value}")

    # Set up the protocol for this specific run
    protocol_ = create_protocol(
        protocol_platform,
        int(protocol_version),
        merge_method=batch_merge_method,
        call_peaks=not (raw_sizes or optimize),  # optimize calls them itself
        label_batches=label_batches,
        alignments=alignments,
        annotations=annotations_file,
        strandedness=strandedness,
        **umi_settings(umi_length, dedup_strategy, umi_error_correction),
        kde_bandwidth=kde_bandwidth,
        kde_kernel=kde_kernel[0],
        call_peaks_method=peak_caller,
    )

    # Get UTR reference data from the organisms GTF annotation file
    logger.info("Preparing utr reference regions")
    utr_reference_regions = core.prepare_utr_reference_regions(
        utr_annotation,
        selected_feature(feature, protocol_),
        generic_utr_end=protocol_.utr_end
        if feature is None or feature.casefold() == "utr"
        else None,
        store=store_intermediate,
        extension=utr_extension(extend_utrs, extension_gap, protocol_, alignments),
        noncoding=noncoding_ends(include_noncoding, noncoding_biotypes, protocol_),
    )

    # Map to the reference UTR the reads that properly aligned to genome
    logger.info("Mapping aligned reads to UTR reference")
    read_mappings = core.map_aligned_reads(
        alignments=alignments,
        utr_regions=utr_reference_regions,
        protocol=protocol_,
        store=store_intermediate,
        n_jobs=cores,
    )

    count_sites(
        read_mappings,
        utr_reference_regions,
        protocol_,
        inputs=alignments,
        summarization_level=summarization_level,
        raw_sizes=raw_sizes,
        kde_bandwidth=kde_bandwidth,
        kde_kernels=kde_kernel,
        peak_caller=peak_caller,
        candidates=candidates,
        scores=scores,
        genome=genome,
        known_sites=known_sites,
        out=out,
        store_intermediate=store_intermediate,
        cores=cores,
        settings={"protocol_platform": protocol_platform, "protocol_version": protocol_version},
    )
