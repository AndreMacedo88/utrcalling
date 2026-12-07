"""UMI error correction: which distinct UMIs of a 5' end are real molecules.

With duplicates removed per 5' end (``dedup_strategy='position'``), each
distinct UMI of a 5' end counts as one molecule. A PCR or sequencing error in
the UMI of a read makes a new, false UMI one base away from the real one: it
has few reads (usually one), while the real UMI has many. This module finds
them, per library (BAM file):

1. **UMI model.** The base composition of the UMIs, per position (synthesised
   random bases are not even). It gives the chance of each UMI, and how many
   distinct UMIs n molecules show.
2. **Error model.** The UMI error rate per base, measured at sparse 5' ends (2
   to 10 UMIs), where a UMI one base away from a UMI with at least 10 times its
   reads is an error; and the distribution of reads per real UMI, from UMIs
   without a higher-ranked neighbour at 5' ends with up to 100 UMIs.
3. **The chance that each UMI is real.** A UMI with a higher-ranked one-base
   neighbour and at most 10 reads is either a molecule of its own or an error
   of its neighbours. Real: one of the 5' end's molecules got this UMI (UMI
   model) and has this many reads (reads per real UMI at this 5' end, which
   starts from the library's). Error: no molecule got it, and its reads are
   errors of its neighbours (Poisson, mean = error rate / 3 x the neighbours'
   reads). Other UMIs are real. Repeated a few times, because the number of
   molecules at the 5' end enters the first explanation.
4. **Whole molecules.** Each 5' end keeps the round(sum of the chances) UMIs
   most likely to be real, so that counts stay whole numbers.

At a sparse 5' end a UMI next to a much larger one is almost surely an error;
at a busy 5' end most UMIs have neighbours by chance, and a UMI is an error
only if its few reads fit that explanation better. The "directional" method of
UMI-tools merges every such neighbour, so it undercounts busy 5' ends.

UMIs are integers, 2 bits per base, the first base in the most significant
bits (A=0, C=1, G=2, T=3); UMIs with N are -1 and are always kept, outside the
models. A library's UMIs come as sorted unique keys, ``site << 2 * length |
UMI``, each with its number of reads.

Ported from the UMI counting of the Cap-Phospho-seq pipeline (``umi_counting.py``),
tested there by simulation and on real libraries. Unlike the pipeline, nothing
here corrects for UMI collisions: that would give fractional molecules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_DIGITS = str.maketrans("ACGT", "0123")
# The UMI error rate per base when no 5' end can measure it (a small library).
DEFAULT_ERROR_RATE = 1e-3
# UMIs with more reads are always real.
MAX_ERROR_READS = 10
# The longest UMIs the correction takes: its UMI model enumerates all 4^length UMIs.
MAX_UMI_LENGTH = 12
# The error model measures the error rate at 5' ends with this many UMIs.
SPARSE_UMIS = (2, 10)
# Reads per real UMI and the UMI composition come from 5' ends with at most this many UMIs.
CLEAN_UMIS = 100
# A parent has at least this many reads, and its error children at most a tenth of them.
PARENT_READS = 10
ERROR_RATIO = 10
# Weight, in UMIs, of the library's reads per real UMI in each 5' end's own distribution.
PRIOR_WEIGHT = 20.0
ITERATIONS = 5
# Probabilities of the UMI space beyond which the UMI model bins them (see UmiModel).
_EXACT_PROBABILITIES = 4**8
_PROBABILITY_BINS = 4096


def encode_umi(umi: str) -> int:
    """A UMI as an integer, 2 bits per base, the first base most significant; -1 with N."""
    return -1 if "N" in umi else int(umi.translate(_DIGITS), 4)


def decode_umi(value: int, umi_length: int) -> str:
    """The bases of an encoded UMI (see :func:`encode_umi`)."""
    return "".join("ACGT"[(value >> shift) & 3] for shift in range(2 * umi_length - 2, -1, -2))


def neighbours(umi: int, umi_length: int) -> list[int]:
    """The 3 x *umi_length* UMIs one base away from an encoded UMI."""
    return [umi ^ (alt << shift) for shift in range(0, 2 * umi_length, 2) for alt in (1, 2, 3)]


class UmiModel:
    """How likely each UMI is, and how many distinct UMIs n molecules show.

    From the base composition of the UMIs, position by position. The expected
    distinct UMIs of n molecules sum 1 - exp(-n p) over all 4^length UMIs; past
    4^8 UMIs, over bins of their probabilities (4096 bins of log p, each at its
    mean p), which changes it by far less than a molecule.

    Args:
        composition: Base counts or frequencies per UMI position (rows) for A,
            C, G and T (columns); None for an even composition.
        umi_length: The UMI length, needed when *composition* is None.

    Raises:
        ValueError: Without a composition or a UMI length.
    """

    def __init__(
        self, composition: np.ndarray | None = None, umi_length: int | None = None
    ) -> None:
        if composition is None:
            if umi_length is None:
                raise ValueError("Give a composition or a UMI length")
            composition = np.ones((umi_length, 4))
        frequencies = np.asarray(composition, dtype=float) + 1e-9
        self.frequencies = frequencies / frequencies.sum(axis=1, keepdims=True)
        self.umi_length = len(self.frequencies)
        self.space = 4**self.umi_length
        probability = np.ones(1)
        for position in self.frequencies:  # the first position: the most significant bits
            probability = np.outer(probability, position).ravel()
        self.probability = probability
        values, counts = np.unique(probability, return_counts=True)
        if len(values) > _EXACT_PROBABILITIES:
            values, counts = _binned(probability)
        self.grid = np.unique(np.concatenate(([0.0], np.geomspace(0.01, 50 * self.space, 800))))
        self.distinct = np.array([(counts * -np.expm1(-n * values)).sum() for n in self.grid])

    def molecules(self, distinct: np.ndarray | float) -> np.ndarray:
        """The molecules expected to show this many distinct UMIs."""
        distinct = np.minimum(np.asarray(distinct, dtype=float), self.distinct[-1])
        return np.interp(distinct, self.distinct, self.grid)

    def umi_probability(self, umis: np.ndarray) -> np.ndarray:
        """The chance that a molecule gets each of these encoded UMIs."""
        return self.probability[np.asarray(umis, dtype=np.int64)]

    @property
    def effective_space(self) -> float:
        """The number of equally likely UMIs that would collide as often as these."""
        return float(1 / (self.probability**2).sum())

    @classmethod
    def from_umis(cls, umis: np.ndarray, umi_length: int) -> UmiModel:
        """The model of the composition of these encoded UMIs (one pseudocount per base)."""
        umis = np.asarray(umis, dtype=np.int64)
        composition = np.zeros((umi_length, 4))
        for position in range(umi_length):
            shift = 2 * (umi_length - 1 - position)
            composition[position] = np.bincount((umis >> shift) & 3, minlength=4)
        return cls(composition + 1)


def _binned(probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities in bins of log p: each bin's mean probability and size."""
    logs = np.log(probability)
    edges = np.linspace(logs.min(), logs.max(), _PROBABILITY_BINS + 1)
    bins = np.clip(np.searchsorted(edges, logs, side="right") - 1, 0, _PROBABILITY_BINS - 1)
    counts = np.bincount(bins, minlength=_PROBABILITY_BINS)
    sums = np.bincount(bins, weights=probability, minlength=_PROBABILITY_BINS)
    filled = counts > 0
    return sums[filled] / counts[filled], counts[filled]


def ranked_neighbour_reads(
    keys: np.ndarray, reads: np.ndarray, umi_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per UMI, the summed and the largest reads of its higher-ranked one-base neighbours.

    Neighbours are UMIs of the same 5' end. One ranks above a UMI if it has
    more reads, or as many and a smaller value: of two UMIs with equal reads,
    only one can be an error of the other.

    Args:
        keys: Sorted unique keys, ``site << 2 * umi_length | UMI``.
        reads: The reads of each key.
        umi_length: The UMI length.
    """
    above_sum = np.zeros(len(keys), dtype=np.int64)
    above_max = np.zeros(len(keys), dtype=np.int64)
    if len(keys) == 0:
        return above_sum, above_max
    for shift in range(0, 2 * umi_length, 2):
        for alt in (1, 2, 3):
            other = keys ^ (alt << shift)
            index = np.minimum(np.searchsorted(keys, other), len(keys) - 1)
            found = keys[index] == other
            other_reads = reads[index]
            above = found & ((other_reads > reads) | ((other_reads == reads) & (other < keys)))
            above_reads = np.where(above, other_reads, 0)
            above_sum += above_reads
            np.maximum(above_max, above_reads, out=above_max)
    return above_sum, above_max


@dataclass
class ErrorModel:
    """The UMI errors and the reads per real UMI of a library."""

    error_rate: float  # per UMI base and read
    # The chance that a real UMI has c reads, for c = 0 to MAX_ERROR_READS (0 is never).
    read_distribution: np.ndarray
    default_used: bool  # whether no 5' end could measure the error rate


def fit_error_model(
    site_umis: np.ndarray,
    reads: np.ndarray,
    above_sum: np.ndarray,
    above_max: np.ndarray,
    umi_length: int,
) -> ErrorModel:
    """The error rate and the reads per real UMI of a library.

    At 5' ends with 2 to 10 UMIs, an error child has a higher-ranked neighbour
    with at least 10 reads and at least 10 times its own; a parent has at least
    10 reads and is no child. The error rate per base is the children's reads
    over the UMI length times the parents' reads; DEFAULT_ERROR_RATE without
    parents. Reads per real UMI: those of the UMIs without a higher-ranked
    neighbour at 5' ends with up to 100 UMIs (half a pseudocount each).

    Args:
        site_umis: For each UMI, the number of distinct UMIs at its 5' end.
        reads: The reads of each UMI.
        above_sum: Their higher-ranked neighbours' summed reads.
        above_max: Their higher-ranked neighbours' largest reads.
        umi_length: The UMI length.
    """
    sparse = (site_umis >= SPARSE_UMIS[0]) & (site_umis <= SPARSE_UMIS[1])
    child = sparse & (above_max >= PARENT_READS) & (reads * ERROR_RATIO <= above_max)
    parent = sparse & (reads >= PARENT_READS) & ~child
    parent_reads = int(reads[parent].sum())
    child_reads = int(reads[child].sum())
    error_rate = child_reads / (umi_length * parent_reads) if parent_reads else DEFAULT_ERROR_RATE
    clean = (site_umis <= CLEAN_UMIS) & (above_sum == 0)
    histogram = np.bincount(
        np.minimum(reads[clean], MAX_ERROR_READS + 1), minlength=MAX_ERROR_READS + 2
    )
    distribution = (histogram[: MAX_ERROR_READS + 1] + 0.5) / (
        histogram.sum() + 0.5 * (MAX_ERROR_READS + 1)
    )
    distribution[0] = 0.0
    return ErrorModel(error_rate, distribution, default_used=not parent_reads)


# log(c!) for the Poisson chance of c error reads, c = 0 to MAX_ERROR_READS.
_LOG_FACTORIAL = np.concatenate(([0.0], np.cumsum(np.log(np.arange(1, MAX_ERROR_READS + 1)))))


def real_umi_probabilities(
    site: np.ndarray,
    umis: np.ndarray,
    reads: np.ndarray,
    above_sum: np.ndarray,
    model: UmiModel,
    errors: ErrorModel,
) -> tuple[np.ndarray, np.ndarray]:
    """The chance that each UMI is real, and the real UMIs expected at each 5' end.

    Args:
        site: Each UMI's 5' end, 0 to n - 1, sorted.
        umis: The encoded UMIs.
        reads: Their reads.
        above_sum: Their higher-ranked neighbours' summed reads.
        model: The library's UMI model.
        errors: The library's error model.

    Returns:
        The chance per UMI, and per 5' end the sum of its UMIs' chances.
    """
    n_sites = int(site[-1]) + 1 if len(site) else 0
    p_real = np.ones(len(umis))
    real = np.bincount(site, minlength=n_sites).astype(float)
    mu = errors.error_rate / 3 * above_sum
    candidate = np.flatnonzero((mu > 0) & (reads <= MAX_ERROR_READS))
    if len(candidate) == 0:
        return p_real, real
    c = reads[candidate]
    p_umi = model.umi_probability(umis[candidate])
    mu_c = mu[candidate]
    error_likelihood = np.exp(-mu_c + c * np.log(mu_c) - _LOG_FACTORIAL[c])  # Poisson(c; mu)
    library = errors.read_distribution
    # Reads per real UMI at each 5' end with candidates: a row per such 5' end.
    with_candidates = np.zeros(n_sites, dtype=bool)
    with_candidates[site[candidate]] = True
    row_of_site = np.cumsum(with_candidates) - 1
    counted = np.flatnonzero(with_candidates[site] & (reads <= MAX_ERROR_READS))
    counted_cell = row_of_site[site[counted]] * (MAX_ERROR_READS + 1) + reads[counted]
    candidate_cell = row_of_site[site[candidate]] * (MAX_ERROR_READS + 1) + c
    cells = int(with_candidates.sum()) * (MAX_ERROR_READS + 1)
    c_site = site[candidate]
    for _ in range(ITERATIONS):
        molecules = model.molecules(real[c_site])
        used = -np.expm1(-molecules * p_umi)  # a molecule of this 5' end got this UMI
        histogram = np.bincount(counted_cell, weights=p_real[counted], minlength=cells)
        share = (histogram[candidate_cell] + PRIOR_WEIGHT * library[c]) / (
            real[c_site] + PRIOR_WEIGHT
        )
        real_odds = used * share
        error_odds = (1 - used) * error_likelihood
        p_real[candidate] = real_odds / (real_odds + error_odds)
        real = np.bincount(site, weights=p_real, minlength=n_sites)
    return p_real, real


def keep_whole_molecules(
    site: np.ndarray, umis: np.ndarray, reads: np.ndarray, p_real: np.ndarray, real: np.ndarray
) -> np.ndarray:
    """Which UMIs each 5' end keeps: the round(sum of chances) most likely real.

    Rounds half up. Of UMIs as likely real, those with more reads come first,
    then the smaller UMI, so the choice does not depend on the order of the
    UMIs.

    Args:
        site: Each UMI's 5' end, 0 to n - 1.
        umis: The encoded UMIs.
        reads: Their reads.
        p_real: Their chances of being real.
        real: Per 5' end, the sum of its UMIs' chances.

    Returns:
        A boolean per UMI: True for those kept.
    """
    keep = np.zeros(len(site), dtype=bool)
    if len(site) == 0:
        return keep
    order = np.lexsort((umis, -reads, -p_real, site))
    ranked_site = site[order]
    first = np.searchsorted(ranked_site, ranked_site)  # each 5' end's first rank
    rank = np.arange(len(order)) - first
    keep[order] = rank < np.floor(real[ranked_site] + 0.5)
    return keep


def correct(
    sites: np.ndarray, umis: np.ndarray, reads: np.ndarray, umi_length: int
) -> tuple[np.ndarray, dict[str, float | bool | int]]:
    """Which distinct UMIs of a library are molecules, and the library's model.

    Args:
        sites: For each distinct UMI of a 5' end, its 5' end: whole numbers
            from 0, one per 5' end.
        umis: The encoded UMIs (see :func:`encode_umi`): -1 with N, kept
            and left out of the models.
        reads: The reads of each.
        umi_length: The UMI length.

    Returns:
        A boolean per UMI, True for the kept ones, and the model: the error
        rate per base, whether the default rate was used, the effective share
        of the UMI space (1 for an even composition) and the UMIs removed.
    """
    sites = np.asarray(sites, dtype=np.int64)
    umis = np.asarray(umis, dtype=np.int64)
    reads = np.asarray(reads, dtype=np.int64)
    rows = np.flatnonzero(umis >= 0)
    keys = (sites[rows] << (2 * umi_length)) | umis[rows]
    order = np.argsort(keys)
    keys = keys[order]
    rows = rows[order]
    sorted_umis = umis[rows]
    sorted_reads = reads[rows]
    new_site = np.ones(len(keys), dtype=bool)
    new_site[1:] = (keys[1:] >> (2 * umi_length)) != (keys[:-1] >> (2 * umi_length))
    site = np.cumsum(new_site) - 1
    distinct = np.bincount(site)
    site_umis = distinct[site]
    above_sum, above_max = ranked_neighbour_reads(keys, sorted_reads, umi_length)
    clean = (site_umis <= CLEAN_UMIS) & (above_sum == 0)
    model = UmiModel.from_umis(sorted_umis[clean], umi_length)
    errors = fit_error_model(site_umis, sorted_reads, above_sum, above_max, umi_length)
    p_real, real = real_umi_probabilities(site, sorted_umis, sorted_reads, above_sum, model, errors)
    keep = np.ones(len(umis), dtype=bool)
    keep[rows] = keep_whole_molecules(site, sorted_umis, sorted_reads, p_real, real)
    summary: dict[str, float | bool | int] = {
        "error_rate_per_base": float(errors.error_rate),
        "default_error_rate_used": bool(errors.default_used),
        "effective_umi_space_share": model.effective_space / model.space,
        "umis_removed": int(len(keep) - keep.sum()),
    }
    return keep, summary
