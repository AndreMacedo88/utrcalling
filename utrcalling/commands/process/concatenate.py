"""`utrcalling process concatenate`: the cells of several count matrices in one."""

from __future__ import annotations

from typing import Annotated

from cyclopts import Parameter


def concatenate(
    *,
    input_paths: Annotated[list[str], Parameter(name=("--input-paths", "-i"), consume_multiple=1)],
    out_path: Annotated[str, Parameter(name=("--out-path", "-o"))],
) -> None:
    """Join the cells of several experiments into one count matrix.

    Sites are matched by UTR and size. A site that only some experiments have
    counts 0 in the cells of the others. The sites are then named again.

    For example:

        utrcalling process concatenate -i batch1.h5ad batch2.h5ad -o both.h5ad

    Args:
        input_paths: Count matrices (.h5ad) to join.
        out_path: Where to write the joined count matrix (.h5ad).
    """
    from utrcalling.core import anndata_processing as ap
    from utrcalling.core import helpers, provenance, qc, storage

    adata_list = [helpers.check_if_path_and_open(path_, method="h5ad") for path_ in input_paths]
    adata_result = ap.concatenate_adata(adata_list=adata_list)
    # The record of the first experiment (the others were made the same way),
    # with the mapping summaries and UMI error models of all of them.
    records = [provenance.recorded(adata) for adata in adata_list]
    joined = qc.join_mapping_summaries([record.get("mapping_summary") for record in records])
    models = qc.join_umi_error_models([record.get("umi_error_model") for record in records])
    provenance.record(
        adata_result, source=adata_list[0], mapping_summary=joined, umi_error_model=models
    )
    # Where some experiment has none, a part would mislead.
    if joined is None:
        adata_result.uns[provenance.KEY].pop("mapping_summary", None)
    if models is None:
        adata_result.uns[provenance.KEY].pop("umi_error_model", None)
    storage.write_anndata(adata_result, out_path)
