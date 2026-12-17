"""
count_matrix.py - sparse count matrix building from UTR size data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import anndata
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix

from utrcalling.core import helpers, module_log
from utrcalling.core.helpers import JOBLIB_DEFAULT_BACKEND
from utrcalling.core.protocol import Protocol

if TYPE_CHECKING:
    import numpy.typing as npt

    from utrcalling.core.peak_calling.callers import SizeTransform


class CountMatrixResult(NamedTuple):
    """Result of generate_counts_and_anno()."""

    count_matrix: csr_matrix
    peaks_var: pd.DataFrame
    peaks_obs: pd.DataFrame


def _process_utr_group_batch(
    batch: list[tuple[int, str, npt.NDArray[np.int32], npt.NDArray[np.int32]]],
    func: SizeTransform | None = None,
) -> list[
    tuple[int, list[npt.NDArray[np.int32]], list[npt.NDArray[np.int32]], list[str], list[int]]
]:
    """Process a batch of UTR groups in a single worker task.

    Module-level so loky can pickle it. Batching amortizes joblib dispatch
    overhead across many UTRs — the per-task work otherwise dominated by
    pickling rather than the actual size-transform compute.

    Args:
        batch: List of (orig_idx, utr_name, sizes_int32, obs_idx_int32) tuples.
            ``orig_idx`` is the UTR's position in the original (pre-sort) group
            list — preserved so callers can re-sort to byte-stable column order.
            ``obs_idx_int32`` is the per-row sparse-matrix row index, replacing
            the previous string-keyed obs-to-row dict so workers receive only
            small int arrays (no large dict pickled per task).
        func: Optional size transform (e.g., KDE peak caller). None = identity.

    Returns:
        A list of (orig_idx, rows_list, data_list, peak_names, peak_sizes), one
        entry per input UTR.
    """
    out = []
    for orig_idx, utr_name, sizes, obs_idx in batch:
        sort_idx = np.argsort(sizes)
        sizes = sizes[sort_idx]
        obs_idx_sorted = obs_idx[sort_idx]

        if func is not None:
            peaks = func(sizes.reshape(-1, 1)).flatten()
        else:
            peaks = sizes

        rows_list: list[npt.NDArray[np.int32]] = []
        data_list: list[npt.NDArray[np.int32]] = []
        peak_names: list[str] = []
        peak_sizes: list[int] = []

        # Pack two 32-bit coordinates in an int64, then count each pair once.
        # Sorting by site first keeps the sparse column and row order stable.
        keys = (peaks.astype(np.int64) << 32) | obs_idx_sorted.astype(np.int64)
        pairs, counts = np.unique(keys, return_counts=True)
        peak_values, starts = np.unique(pairs >> 32, return_index=True)
        for peak_val, start, stop in zip(
            peak_values, starts, np.append(starts, len(pairs))[1:], strict=True
        ):
            rows_list.append(pairs[start:stop].astype(np.int32))
            data_list.append(counts[start:stop].astype(np.int32))
            peak_names.append(f"{utr_name}-{int(peak_val)}")
            peak_sizes.append(int(peak_val))

        out.append((orig_idx, rows_list, data_list, peak_names, peak_sizes))
    return out


# Threshold for parallelizing UTR processing — avoids joblib overhead on small datasets
_PARALLEL_UTR_THRESHOLD = 50


def generate_counts_and_anno(
    utr_sizes: pd.DataFrame,
    protocol: Protocol,
    size_transform: SizeTransform | None = None,
    n_jobs: int | None = None,
) -> CountMatrixResult:
    """Transform UTR sizes per group and build a sparse count matrix.

    Groups molecules by UTR, optionally transforms each UTR's size distribution
    via ``size_transform`` (e.g. KDE peak calling), and assembles a sparse
    (observations x peaks) count matrix with associated var and obs DataFrames.
    Parallelizes across UTRs with joblib when the number of UTRs exceeds the
    threshold; per-UTR work is bundled into ``n_workers * 4`` batches and
    BLAS/OpenMP threads are pinned to one per worker to avoid oversubscription
    from the KDE inside ``size_transform``.

    Args:
        utr_sizes: Flat DataFrame with columns (utr_name, observation_id, utr_size).
        protocol: A Protocol instance with annotations and
            barcode_column_name attributes.
        size_transform: Optional callable to transform UTR sizes per group.
            When None, raw sizes are used directly (identity).
        n_jobs: Worker process count. ``None`` falls back to
            :data:`utrcalling.core.helpers.JOBLIB_DEFAULT_N_JOBS`. Non-positive
            values resolve to ``get_number_cores(left_out=1)``.

    Returns:
        A CountMatrixResult(count_matrix, peaks_var, peaks_obs) namedtuple.
        Without barcode annotations, peaks_obs only has the observation IDs.
    """
    logger = module_log.module_logger()

    annotations = protocol.annotations
    func = size_transform

    logger.info("Generating and counting UTR sizes")

    # Build observation vocabulary — deterministic alphabetical row ordering.
    # IMPORTANT: derive the vocabulary from the (small) set of distinct
    # observation ids, never via ``.astype(str)`` on the full column. On bulk
    # RNA-seq this column has ~1e9 rows but only a handful of categories (one per
    # sample); casting the whole column to strings materialises ~1e9 Python str
    # objects and exhausts RAM (OOM). ``.unique()`` on a Categorical returns just
    # the present categories, which we then sort to lock row ordering.
    obs_series = utr_sizes["observation_id"]
    obs_ids = obs_series.unique()
    # A missing ID is not an observation: such reads are caught below.
    obs_ids_sorted = np.sort(np.asarray(obs_ids[pd.notna(obs_ids)]).astype(str))
    n_obs = len(obs_ids_sorted)

    # Pre-encode observation_id to int32 row indices ONCE (workers receive only
    # int arrays). For a Categorical, map through the small per-category code
    # space instead of building a ~1e9-row string Categorical.
    if isinstance(obs_series.dtype, pd.CategoricalDtype):
        cat_strs = np.asarray(obs_series.cat.categories).astype(str)
        pos = {s: i for i, s in enumerate(obs_ids_sorted)}
        code_to_obsidx = np.fromiter(
            (pos.get(s, -1) for s in cat_strs), dtype=np.int32, count=len(cat_strs)
        )
        codes = obs_series.cat.codes.to_numpy()
        safe = np.where(codes >= 0, codes, 0)
        obs_idx_arr = np.where(codes >= 0, code_to_obsidx[safe], -1).astype(np.int32)
    else:
        obs_idx_arr = pd.Categorical(
            obs_series.astype(str), categories=obs_ids_sorted
        ).codes.astype(np.int32, copy=False)
    if (obs_idx_arr < 0).any():
        raise ValueError("Found unmapped observation_id (NaN?) in utr_sizes")

    # Pre-extract per-UTR groups WITHOUT a pandas groupby (which, on ~1e9 rows,
    # copies every group into a sub-frame) and WITHOUT copying the frame. Sort
    # rows once by the utr_name category code, then slice the sorted size/obs
    # arrays at group boundaries — each group's arrays are cheap views. Groups
    # are emitted in category-code order, i.e. the same order that
    # groupby(observed=True) uses, so ``orig_idx`` (and the var column order it
    # controls) stays byte-stable vs the old path. Within-group row order is
    # irrelevant: ``_process_utr_group_batch`` re-sorts by size.
    utr_col = utr_sizes["utr_name"]
    if not isinstance(utr_col.dtype, pd.CategoricalDtype):
        utr_col = utr_col.astype("category")
    utr_codes = utr_col.cat.codes.to_numpy()
    utr_categories = np.asarray(utr_col.cat.categories)
    sizes_arr = utr_sizes["utr_size"].to_numpy().astype(np.int32, copy=False)

    order = np.argsort(utr_codes, kind="stable")
    s_codes = utr_codes[order]
    s_sizes = sizes_arr[order]
    s_obs = obs_idx_arr[order]
    del order
    # Drop rows whose utr_name is NaN (code -1, sorted to the front), matching
    # groupby's default dropna behaviour.
    first_valid = int(np.searchsorted(s_codes, 0))
    s_codes = s_codes[first_valid:]
    s_sizes = s_sizes[first_valid:]
    s_obs = s_obs[first_valid:]

    uniq_codes, starts = np.unique(s_codes, return_index=True)
    bounds = np.append(starts, len(s_codes))
    groups: list[tuple[int, str, npt.NDArray[np.int32], npt.NDArray[np.int32]]] = [
        (
            i,
            str(utr_categories[code]),
            s_sizes[bounds[i] : bounds[i + 1]],
            s_obs[bounds[i] : bounds[i + 1]],
        )
        for i, code in enumerate(uniq_codes)
    ]
    n_utrs = len(groups)

    logger.info("Processing %d UTRs", n_utrs)

    if n_utrs > _PARALLEL_UTR_THRESHOLD:
        # Resolve worker count: explicit n_jobs, else JOBLIB_DEFAULT_N_JOBS.
        # Non-positive resolves to all-but-one (cgroup/affinity-aware).
        n_workers = helpers.resolve_n_jobs(n_jobs)

        # Sort UTRs descending by molecule count, then round-robin into
        # n_workers*4 batches. loky doesn't work-steal mid-task, so without
        # this static load balance the long-tail UTRs cluster onto a few
        # workers and stall the rest.
        groups.sort(key=lambda g: -len(g[2]))
        n_batches = max(1, min(n_workers * 4, n_utrs))
        batches = [groups[i::n_batches] for i in range(n_batches)]

        logger.info("Parallelizing across UTRs (%d workers, %d batches)", n_workers, n_batches)

        # inner_max_num_threads=1 prevents BLAS/OpenMP inside sklearn's KDE
        # from spawning extra threads per worker — without it 27 workers x
        # ~8 BLAS threads = 200+ threads competing for cores on a 27-core box.
        # joblib requires `backend` here when passing inner_max_num_threads.
        try:
            with joblib.parallel_config(backend=JOBLIB_DEFAULT_BACKEND, inner_max_num_threads=1):
                batch_results = list(
                    joblib.Parallel(n_jobs=n_workers, return_as="generator")(
                        joblib.delayed(_process_utr_group_batch)(b, func) for b in batches
                    )
                )
        finally:
            helpers.shutdown_joblib_pool()

        # Flatten and re-sort to original (category) order so peak columns
        # come out in the same order as the serial path.
        flat = [item for br in batch_results for item in br]
        flat.sort(key=lambda x: x[0])
    else:
        flat = _process_utr_group_batch(groups, func)

    # Assemble sparse triplets in original UTR order
    all_rows, all_cols, all_data = [], [], []
    peak_names = []
    peak_utr_sizes = []
    col_offset = 0

    for _orig_idx, rows_list, data_list, names_list, sizes_list in flat:
        for rows, data, name, size in zip(
            rows_list, data_list, names_list, sizes_list, strict=True
        ):
            all_rows.append(rows)
            all_cols.append(np.full(len(rows), col_offset, dtype=np.int32))
            all_data.append(data)
            peak_names.append(name)
            peak_utr_sizes.append(size)
            col_offset += 1

    logger.info("Finished generating and counting UTR sizes")

    # Build sparse matrix once
    if all_rows:
        rows = np.concatenate(all_rows)
        cols = np.concatenate(all_cols)
        data = np.concatenate(all_data)
    else:
        rows = np.array([], dtype=np.int32)
        cols = np.array([], dtype=np.int32)
        data = np.array([], dtype=np.int32)

    X = csr_matrix(coo_matrix((data, (rows, cols)), shape=(n_obs, col_offset)))

    # Build var
    peaks_var = pd.DataFrame({"utr_size": peak_utr_sizes}, index=peak_names)

    logger.info("Adding annotations")
    if protocol.barcode_column_name:
        peaks_obs = annotations.set_index(protocol.barcode_column_name)
        peaks_obs = peaks_obs.reindex(index=obs_ids_sorted)
        return CountMatrixResult(X, peaks_var, peaks_obs)
    else:
        # No per-observation annotation columns, but still carry the observation
        # identities as the obs index. Without this, AnnData falls back to
        # positional integer names ('0', '1', ...) and the sample/cell identity
        # (e.g. a TruSeq sample_id) is lost.
        peaks_obs = pd.DataFrame(index=pd.Index(obs_ids_sorted, name="observation_id"))
        sample_columns = [c for c in annotations if "sample_id" in c.lower()]
        if sample_columns:
            sample = sample_columns[0]
            ids = annotations[sample].astype(str)
            if protocol.label_batches and protocol.batches_range is not None:
                ids = ids + "-" + np.asarray(protocol.batches_range, dtype=str)
            if peaks_obs.index.isin(ids).all():
                peaks_obs = (
                    annotations.drop(columns=sample)
                    .set_index(pd.Index(ids, name="observation_id"))
                    .reindex(peaks_obs.index)
                )
            else:
                logger.warning(
                    "The sample_ids of the annotations file do not cover every sample "
                    "counted, so the matrix gets none of the file's columns (.obs)."
                )
        return CountMatrixResult(X, peaks_var, peaks_obs)


def add_to_peaks_var(peak_var: pd.DataFrame, annotations: pd.DataFrame) -> pd.DataFrame:
    """Join UTR reference annotations onto the peaks var DataFrame.

    Splits each peak name (e.g., 'GENE-100') to recover the source utr_name,
    then left-joins the reference annotations.

    Args:
        peak_var: Peaks variable DataFrame indexed by peak names.
        annotations: UTR reference DataFrame indexed by utr_name.

    Returns:
        An enriched peaks var DataFrame with reference columns appended.
    """
    logger = module_log.module_logger()
    logger.info("Adding reference annotations to the final result")

    annotations["utr_name"] = annotations.index

    peak_var_new = peak_var.copy(deep=True)
    # Split on the *last* hyphen to handle UTR names that contain hyphens
    # e.g., "RP11-123B3.1-42" → utr_name="RP11-123B3.1", peak_size="42"
    peak_var_new["utr_name"] = peak_var_new.index.str.replace(r"-(\d+)$", "", regex=True)

    # Same as join(rsuffix="_right"), which pandas 3 deprecates; its replacement
    # (join(suffixes=...)) does not exist in pandas 2.
    overlap = annotations.columns.intersection(peak_var_new.columns)
    right = annotations.rename(columns={col: f"{col}_right" for col in overlap})
    peak_var_new = peak_var_new.join(right, on="utr_name", how="left")

    peak_var_new = peak_var_new.drop("utr_name_right", axis=1)

    return peak_var_new


def generate_count_matrix_anndata(
    count_matrix: csr_matrix, var: pd.DataFrame, obs: pd.DataFrame | None = None
) -> anndata.AnnData:
    """Wrap a sparse count matrix and metadata into an AnnData object.

    Args:
        count_matrix: Sparse (observations x peaks) count matrix.
        var: Peaks variable DataFrame (one row per peak).
        obs: Optional observations DataFrame (one row per cell/sample).

    Returns:
        An AnnData object ready for downstream analysis.
    """
    logger = module_log.module_logger()
    logger.info("Generating Count Matrix")

    count_matrix_anndata = anndata.AnnData(X=count_matrix, var=var, obs=obs)
    return count_matrix_anndata


def utr_bandwidths(utr_sizes: pd.DataFrame, bandwidth: str) -> pd.Series:
    """The bandwidth that a rule gives each UTR's KDE, from its molecules' sizes.

    Groups the molecules as :func:`generate_counts_and_anno` does, without a
    pandas groupby (which copies every group), and sorts each UTR's sizes, as
    peak calling does, so the values match those of `call-peaks` exactly.

    Args:
        utr_sizes: Flat DataFrame with columns (utr_name, observation_id, utr_size).
        bandwidth: A rule, such as ``scott:0.5`` (see peak_calling.bandwidth_rules).

    Returns:
        Each UTR's bandwidth (NaN for 3 molecules or fewer), indexed by UTR name.
    """
    from utrcalling.core.peak_calling.bandwidth_rules import utr_bandwidth

    utr_col = utr_sizes["utr_name"]
    if not isinstance(utr_col.dtype, pd.CategoricalDtype):
        utr_col = utr_col.astype("category")
    codes = utr_col.cat.codes.to_numpy()
    sizes = utr_sizes["utr_size"].to_numpy()
    named = codes >= 0  # rows without a UTR name (code -1) belong to no UTR
    codes, sizes = codes[named], sizes[named]
    order = np.lexsort((sizes, codes))  # by UTR, then size
    codes, sizes = codes[order], sizes[order]
    present, starts = np.unique(codes, return_index=True)
    bounds = np.append(starts, len(codes))
    values = [
        utr_bandwidth(sizes[bounds[i] : bounds[i + 1]], bandwidth) for i in range(len(present))
    ]
    names = np.asarray(utr_col.cat.categories)[present]
    return pd.Series(values, index=pd.Index(names, name="utr_name"), dtype=np.float64)
