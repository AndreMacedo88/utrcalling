"""`utrcalling map-reads`: the first half of the pipeline, from aligned reads to read mappings."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from cyclopts import Parameter

from utrcalling.commands.options import (
    INPUTS,
    OUTPUT,
    Alignments,
    AnnotationsFile,
    Cores,
    DedupStrategy,
    ExtendUtrs,
    ExtensionGap,
    Feature,
    IncludeNoncoding,
    LabelBatches,
    LogLevel,
    NoLogFile,
    NoncodingBiotypes,
    ProtocolPlatform,
    ProtocolVersion,
    Strandedness,
    UmiErrorCorrection,
    UmiLength,
    create_protocol,
    noncoding_ends,
    selected_feature,
    umi_settings,
    utr_extension,
)


def map_reads(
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
    log_level: LogLevel = "info",
    no_log_file: NoLogFile = False,
    cores: Annotated[Cores, Parameter(group=OUTPUT)] = None,
) -> None:
    """Build the UTR reference and map the reads to it, for `count` to continue.

    Stores the UTR reference and each BAM's read mappings in ./intermediate/,
    with mapping_summary.tsv: the alignments skipped at each check, and the
    reads and molecules left, per BAM file. Give `count` the same annotation file and --label-batches: they decide
    the observation names stored with the mappings.

    For example:

        utrcalling map-reads mus_musculus.gtf -a wt.bam ko.bam -A experiment.csv

    Args:
        utr_annotation: GTF file with the genome annotation (plain or gzipped).
    """

    from utrcalling.core import core, qc, storage
    from utrcalling.core.module_log import module_logger

    # Set up logging
    store_log = not no_log_file
    log_dir = Path.cwd() if store_log else None
    logger = module_logger(disable=False, store_log=store_log, log_dir=log_dir, level=log_level)
    for arg, value in locals().items():
        logger.info(f"║ Argument {arg}: {value}\n")

    # Set up the protocol for this specific run
    protocol_ = create_protocol(
        protocol_platform,
        int(protocol_version),
        label_batches=label_batches,
        alignments=alignments,
        annotations=annotations_file,
        strandedness=strandedness,
        **umi_settings(umi_length, dedup_strategy, umi_error_correction),
    )

    # Get UTR reference data from the organisms GTF annotation file
    logger.info("Preparing utr reference regions")
    utr_reference_regions = core.prepare_utr_reference_regions(
        utr_annotation,
        selected_feature(feature, protocol_),
        generic_utr_end=protocol_.utr_end
        if feature is None or feature.casefold() == "utr"
        else None,
        store=True,
        extension=utr_extension(extend_utrs, extension_gap, protocol_, alignments),
        noncoding=noncoding_ends(include_noncoding, noncoding_biotypes, protocol_),
    )

    # Map to the reference UTR the reads that properly aligned to genome
    logger.info("Mapping aligned reads to UTR reference")
    read_mappings = core.map_aligned_reads(
        alignments, utr_reference_regions, protocol_, store=True, n_jobs=cores
    )
    frames = read_mappings if isinstance(read_mappings, list) else [read_mappings]
    summary = qc.mapping_summary(
        alignments, [frame.attrs["mapping_summary"] for frame in frames], counting={}
    )
    storage.write_table(summary, "./intermediate/mapping_summary.tsv")
    logger.info("Mapping summary: %s", summary.loc["total"].to_dict())
