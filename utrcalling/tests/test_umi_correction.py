"""UMI error correction: neighbours, the UMI and error models, P(real), whole molecules."""

import math
import unittest

import numpy as np

from utrcalling.core import umi_correction as uc

# Uneven UMI bases, as synthesised random bases are (A, C, G, T at each position).
COMPOSITION = np.array([0.32, 0.25, 0.25, 0.18])


def _keys(sites, umis, umi_length=8):
    return (np.asarray(sites, dtype=np.int64) << (2 * umi_length)) | np.asarray(umis)


def simulate_library(rng, mean_reads, error_rate, umi_length=8, top=30_000):
    """A library with known molecules: 20,000 sparse 5' ends and 200 busy ones.

    Sparse ends have geometric numbers of molecules (mean 3.3), busy ones 10 to
    *top*. UMIs are drawn from COMPOSITION; reads per molecule are zero-truncated
    negative binomial (shape 1, mean *mean_reads* before truncation); each base
    of each read changes with *error_rate* (to one of the 3 other bases).

    Returns:
        The true molecules and distinct real UMIs of each 5' end; and per distinct
        (5' end, UMI) of the reads, its 5' end, UMI and reads.
    """
    sizes = np.concatenate(
        [rng.geometric(0.3, 20_000), np.round(np.geomspace(10, top, 200)).astype(int)]
    )
    site = np.repeat(np.arange(len(sizes)), sizes)
    bases = rng.choice(4, size=(len(site), umi_length), p=COMPOSITION)
    umis = bases @ (4 ** np.arange(umi_length - 1, -1, -1))
    reads = rng.negative_binomial(1, 1 / (1 + mean_reads), len(site))
    while (zero := reads == 0).any():
        reads[zero] = rng.negative_binomial(1, 1 / (1 + mean_reads), zero.sum())
    true_keys = np.unique(_keys(site, umis, umi_length))
    true_distinct = np.bincount(true_keys >> (2 * umi_length), minlength=len(sizes))
    # Erroneous reads: per UMI position, the reads with an error there.
    ends = np.cumsum(reads)
    read_index, pattern = [], []
    for shift in range(0, 2 * umi_length, 2):
        hit = np.unique(rng.integers(0, ends[-1], rng.binomial(ends[-1], error_rate)))
        read_index.append(hit)
        pattern.append(rng.integers(1, 4, len(hit)) << shift)
    error_reads, inverse = np.unique(np.concatenate(read_index), return_inverse=True)
    error_pattern = np.zeros(len(error_reads), dtype=np.int64)
    np.bitwise_xor.at(error_pattern, inverse, np.concatenate(pattern))
    molecule = np.searchsorted(ends, error_reads, side="right")
    clean_reads = reads - np.bincount(molecule, minlength=len(site))
    keys = np.concatenate(
        [
            _keys(site, umis, umi_length),
            _keys(site[molecule], umis[molecule] ^ error_pattern, umi_length),
        ]
    )
    counts = np.concatenate([clean_reads, np.ones(len(molecule), dtype=np.int64)])
    distinct_keys, inverse = np.unique(keys, return_inverse=True)
    key_reads = np.bincount(inverse, weights=counts).astype(np.int64)
    present = key_reads > 0
    distinct_keys, key_reads = distinct_keys[present], key_reads[present]
    mask = (1 << (2 * umi_length)) - 1
    return sizes, true_distinct, distinct_keys >> (2 * umi_length), distinct_keys & mask, key_reads


class TestEncoding(unittest.TestCase):
    def test_two_bits_per_base_first_base_most_significant(self):
        self.assertEqual(uc.encode_umi("ACGT"), 0b00011011)
        self.assertEqual(uc.encode_umi("TAAA"), 3 << 6)
        self.assertEqual(uc.decode_umi(uc.encode_umi("GATTACA"), 7), "GATTACA")

    def test_umis_with_n_are_minus_one(self):
        self.assertEqual(uc.encode_umi("ACNT"), -1)

    def test_neighbours_differ_at_one_base(self):
        umi = uc.encode_umi("ACGTACGT")
        found = uc.neighbours(umi, 8)
        self.assertEqual(len(set(found)), 24)
        for neighbour in found:
            changed = [a != b for a, b in zip(uc.decode_umi(neighbour, 8), "ACGTACGT", strict=True)]
            self.assertEqual(sum(changed), 1)


class TestRankedNeighbourReads(unittest.TestCase):
    def test_more_reads_rank_above(self):
        parent, child = uc.encode_umi("AAAA"), uc.encode_umi("AAAC")
        keys = np.sort(_keys([0, 0], [parent, child], 4))
        reads = np.array([50, 2])  # AAAA < AAAC
        above_sum, above_max = uc.ranked_neighbour_reads(keys, reads, 4)
        self.assertListEqual(above_sum.tolist(), [0, 50])
        self.assertListEqual(above_max.tolist(), [0, 50])

    def test_equal_counts_allow_only_one_direction_as_in_the_pipeline(self):
        keys = np.sort(_keys([0, 0], [uc.encode_umi("AAAA"), uc.encode_umi("AAAT")], 4))
        for count in (1, 2, 10):
            total, largest = uc.ranked_neighbour_reads(keys, np.array([count, count]), 4)
            self.assertListEqual(total.tolist(), [0, count])
            self.assertListEqual(largest.tolist(), [0, count])

    def test_low_depth_ties_can_hide_genuine_neighbours(self):
        # A two-read molecule split by one sequencing error looks identical
        # to two real adjacent singleton UMIs. Keep this limitation visible.
        sites = np.repeat(np.arange(1000), 2)
        base = np.random.default_rng(128).integers(0, 4**8, 1000)
        umis = np.column_stack([base, base ^ 1]).ravel()
        keep, model = uc.correct(sites, umis, np.ones_like(sites), 8)
        self.assertTrue(model["default_error_rate_used"])
        self.assertEqual(keep.sum(), 1000)
        np.testing.assert_array_equal(umis[keep], base & ~1)
        # If the two tags dominate the entire library, the fitted base
        # composition gives a high chance of genuine neighbours.
        biased = np.tile([uc.encode_umi("AAAAAAAC"), uc.encode_umi("AAAAAAAA")], 1000)
        keep, _ = uc.correct(sites, biased, np.ones_like(sites), 8)
        self.assertTrue(keep.all())

    def test_sums_and_maxima_of_several_neighbours(self):
        umis = [uc.encode_umi(u) for u in ("AAAA", "AAAC", "CAAA", "ACAA")]
        keys = _keys([0, 0, 0, 0], umis, 4)
        order = np.argsort(keys)
        reads = np.array([1, 30, 20, 5])[order]  # AAAA has three larger neighbours
        above_sum, above_max = uc.ranked_neighbour_reads(keys[order], reads, 4)
        self.assertEqual(above_sum[reads == 1][0], 55)
        self.assertEqual(above_max[reads == 1][0], 30)

    def test_neighbours_at_other_5prime_ends_do_not_count(self):
        keys = np.sort(_keys([0, 1], [uc.encode_umi("AAAA"), uc.encode_umi("AAAC")], 4))
        above_sum, _ = uc.ranked_neighbour_reads(keys, np.array([50, 1]), 4)
        self.assertListEqual(above_sum.tolist(), [0, 0])

    def test_no_umis(self):
        above_sum, above_max = uc.ranked_neighbour_reads(np.zeros(0, dtype=np.int64), [], 8)
        self.assertEqual(len(above_sum) + len(above_max), 0)


class TestUmiModel(unittest.TestCase):
    def test_even_composition_inverts_the_collision_formula(self):
        model = uc.UmiModel(umi_length=8)
        space = 4**8
        for distinct in (100, 5_000, 30_000):
            expected = -space * math.log(1 - distinct / space)
            self.assertAlmostEqual(float(model.molecules(distinct)) / expected, 1, delta=1e-3)
        self.assertAlmostEqual(model.effective_space, space)

    def test_uneven_composition(self):
        model = uc.UmiModel(np.tile(COMPOSITION, (8, 1)))
        expected = 1 / (COMPOSITION**2).sum() ** 8
        self.assertAlmostEqual(model.effective_space / expected, 1, delta=1e-7)
        self.assertAlmostEqual(
            float(model.umi_probability([uc.encode_umi("ACGTACGT")])[0]),
            (0.32 * 0.25 * 0.25 * 0.18) ** 2,
        )
        # Uneven UMIs collide more: more molecules behind as many distinct UMIs.
        self.assertGreater(model.molecules(5_000), uc.UmiModel(umi_length=8).molecules(5_000))

    def test_long_umis_bin_their_probabilities(self):
        # Each position its own frequencies: 4^9 distinct probabilities, binned.
        frequencies = np.random.default_rng(4).dirichlet([20, 20, 20, 20], size=9)
        model = uc.UmiModel(frequencies)
        self.assertEqual(len(np.unique(model.probability)), 4**9)
        for n in (1_000.0, 100_000.0):
            exact = (-np.expm1(-n * model.probability)).sum()
            self.assertAlmostEqual(float(model.molecules(exact)) / n, 1, delta=1e-3)

    def test_composition_of_umis(self):
        umis = [uc.encode_umi(u) for u in ("AC", "AG", "AT")]
        model = uc.UmiModel.from_umis(np.array(umis), 2)
        # A at the first position 3 times (+1 pseudocount each base), C, G, T once each.
        np.testing.assert_allclose(model.frequencies[0], [4 / 7, 1 / 7, 1 / 7, 1 / 7], atol=1e-8)
        np.testing.assert_allclose(model.frequencies[1], [1 / 7, 2 / 7, 2 / 7, 2 / 7], atol=1e-8)

    def test_needs_a_composition_or_a_length(self):
        with self.assertRaisesRegex(ValueError, "composition or a UMI length"):
            uc.UmiModel()


def _sparse_ends(rng, n_ends, error_rate, parent_reads=50, umi_length=8):
    """5' ends of 3 molecules with *parent_reads* reads each, with UMI errors.

    Returns sorted keys, reads, and the per-UMI inputs of fit_error_model.
    """
    keys, reads = [], []
    for site in range(n_ends):
        umis = rng.choice(4**umi_length, 3, replace=False)
        counts = {}
        for umi in umis:
            errors = rng.binomial(parent_reads, error_rate * umi_length)
            counts[umi] = parent_reads - errors
            for _ in range(errors):
                child = int(umi) ^ (int(rng.integers(1, 4)) << int(2 * rng.integers(umi_length)))
                counts[child] = counts.get(child, 0) + 1
        for umi, count in counts.items():
            keys.append((site << (2 * umi_length)) | int(umi))
            reads.append(count)
    order = np.argsort(keys)
    keys, reads = np.array(keys)[order], np.array(reads)[order]
    site = keys >> (2 * umi_length)
    site_umis = np.bincount(site)[site]
    above_sum, above_max = uc.ranked_neighbour_reads(keys, reads, umi_length)
    return keys, reads, site_umis, above_sum, above_max


class TestErrorModel(unittest.TestCase):
    def test_measures_a_known_error_rate(self):
        rng = np.random.default_rng(3)
        _, reads, site_umis, above_sum, above_max = _sparse_ends(rng, 4_000, 0.002)
        model = uc.fit_error_model(site_umis, reads, above_sum, above_max, 8)
        self.assertAlmostEqual(model.error_rate / 0.002, 1, delta=0.1)
        self.assertFalse(model.default_used)

    def test_reads_per_real_umi(self):
        rng = np.random.default_rng(3)
        _, reads, site_umis, above_sum, above_max = _sparse_ends(rng, 200, 0.0, parent_reads=4)
        model = uc.fit_error_model(site_umis, reads, above_sum, above_max, 8)
        self.assertEqual(model.read_distribution[0], 0)
        self.assertEqual(int(np.argmax(model.read_distribution)), 4)
        self.assertEqual(len(model.read_distribution), uc.MAX_ERROR_READS + 1)

    def test_default_rate_without_parents(self):
        rng = np.random.default_rng(3)
        _, reads, site_umis, above_sum, above_max = _sparse_ends(rng, 50, 0.01, parent_reads=5)
        model = uc.fit_error_model(site_umis, reads, above_sum, above_max, 8)
        self.assertEqual(model.error_rate, uc.DEFAULT_ERROR_RATE)
        self.assertTrue(model.default_used)


def _p_real(sites, umis, reads, error_rate=0.002):
    """P(real) of each UMI, in the order given, with an even UMI model."""
    keys = _keys(sites, umis)
    order = np.argsort(keys)
    sorted_reads = np.asarray(reads)[order]
    above_sum, _ = uc.ranked_neighbour_reads(keys[order], sorted_reads, 8)
    errors = uc.ErrorModel(error_rate, np.full(uc.MAX_ERROR_READS + 1, 0.1), False)
    p_real, real = uc.real_umi_probabilities(
        np.asarray(sites)[order],
        np.asarray(umis)[order],
        sorted_reads,
        above_sum,
        uc.UmiModel(umi_length=8),
        errors,
    )
    result = np.empty(len(order))
    result[order] = p_real
    return result, real


class TestRealUmiProbabilities(unittest.TestCase):
    parent = uc.encode_umi("ACGTACGT")
    child = uc.encode_umi("ACGTACGA")

    def test_a_one_read_neighbour_of_a_big_umi_is_an_error(self):
        p_real, real = _p_real([0, 0], [self.parent, self.child], [1_000, 1])
        self.assertEqual(p_real[0], 1)
        self.assertLess(p_real[1], 1e-3)
        self.assertAlmostEqual(real[0], 1, delta=1e-3)

    def test_ten_reads_each_support_two_real_molecules(self):
        p_real, _ = _p_real([0, 0], [self.parent, self.child], [10, 10])
        self.assertGreater(p_real.min(), 0.999)

    def test_umis_without_larger_neighbours_or_with_many_reads_are_real(self):
        far = uc.encode_umi("TTTTTTTT")
        p_real, real = _p_real([0, 0, 0], [self.parent, self.child, far], [1_000, 11, 1])
        np.testing.assert_array_equal(p_real, [1, 1, 1])
        self.assertEqual(real.tolist(), [3])

    def test_a_busy_5prime_end_keeps_chance_neighbours(self):
        # 30,000 molecules use most UMIs: a UMI next to a big one is likely a molecule.
        rng = np.random.default_rng(5)
        umis = np.unique(rng.integers(0, 4**8, 30_000))
        reads = np.full(len(umis), 5)
        p_real, _ = _p_real(np.zeros(len(umis), dtype=np.int64), umis, reads, 0.004)
        self.assertGreater(p_real.mean(), 0.99)


class TestKeepWholeMolecules(unittest.TestCase):
    def test_keeps_the_rounded_sum_of_chances_half_up(self):
        site = np.array([0, 0, 0, 1, 1, 1])
        umis = np.array([1, 2, 3, 1, 2, 3])
        reads = np.array([50, 1, 1, 50, 1, 1])
        p_real = np.array([1, 0.75, 0.75, 1, 0.7, 0.7])
        real = np.array([2.5, 2.4])
        keep = uc.keep_whole_molecules(site, umis, reads, p_real, real)
        self.assertListEqual(keep.tolist(), [True, True, True, True, True, False])

    def test_ties_go_to_more_reads_then_the_smaller_umi(self):
        site = np.zeros(4, dtype=np.int64)
        umis = np.array([9, 8, 7, 6])
        reads = np.array([3, 1, 2, 1])
        p_real = np.full(4, 0.5)
        keep = uc.keep_whole_molecules(site, umis, reads, p_real, np.array([2.0]))
        self.assertListEqual(keep.tolist(), [True, False, True, False])
        keep = uc.keep_whole_molecules(site, umis, np.ones(4), p_real, np.array([1.0]))
        self.assertListEqual(keep.tolist(), [False, False, False, True])

    def test_nothing(self):
        empty = np.zeros(0)
        self.assertEqual(len(uc.keep_whole_molecules(empty, empty, empty, empty, empty)), 0)


class TestCorrect(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        _, _, self.sites, self.umis, self.reads = simulate_library(
            rng, mean_reads=10, error_rate=0.003, top=3_000
        )

    def test_removes_errors_and_reports_the_model(self):
        keep, model = uc.correct(self.sites, self.umis, self.reads, 8)
        self.assertEqual(model["umis_removed"], len(keep) - keep.sum())
        self.assertGreater(model["umis_removed"], 0)
        self.assertAlmostEqual(model["error_rate_per_base"] / 0.003, 1, delta=0.15)
        self.assertFalse(model["default_error_rate_used"])
        self.assertLess(model["effective_umi_space_share"], 1)
        # Plain Python values, which JSON (parquet attrs) and h5ad files can hold.
        self.assertListEqual([type(value) for value in model.values()], [float, bool, float, int])

    def test_does_not_depend_on_the_order_of_the_umis(self):
        keep, _ = uc.correct(self.sites, self.umis, self.reads, 8)
        order = np.random.default_rng(1).permutation(len(self.sites))
        shuffled, _ = uc.correct(self.sites[order], self.umis[order], self.reads[order], 8)
        kept = set(zip(self.sites[keep].tolist(), self.umis[keep].tolist(), strict=True))
        kept_shuffled = set(
            zip(
                self.sites[order][shuffled].tolist(),
                self.umis[order][shuffled].tolist(),
                strict=True,
            )
        )
        self.assertSetEqual(kept, kept_shuffled)

    def test_umis_with_n_are_kept_and_left_out(self):
        parent, child = uc.encode_umi("ACGTACGT"), uc.encode_umi("ACGTACGA")
        keep, model = uc.correct([0, 0, 0], [parent, child, -1], [1_000, 1, 1], 8)
        self.assertListEqual(keep.tolist(), [True, False, True])
        self.assertEqual(model["umis_removed"], 1)

    def test_an_empty_library(self):
        keep, model = uc.correct([], [], [], 8)
        self.assertEqual(len(keep), 0)
        self.assertTrue(model["default_error_rate_used"])
        self.assertEqual(model["umis_removed"], 0)
        self.assertAlmostEqual(model["effective_umi_space_share"], 1)


class TestSimulatedLibraries(unittest.TestCase):
    """Kept UMIs over the true distinct UMIs, at sparse and busy 5' ends.

    The bounds are what the pipeline's reference implementation reaches on the
    same simulations: within 1.5% at 5' ends with up to 1,000 molecules and 2%
    at busier ones, except with 0.4% errors and 25 reads per molecule, where
    busy 5' ends get up to 10% too many (9.5% for the reference with these UMI
    bases). Without errors, allow small losses from chance neighbours.
    """

    def test_8_nt_umis(self):
        for mean_reads in (4, 25):
            for error_rate in (0.0, 0.001, 0.004):
                with self.subTest(mean_reads=mean_reads, error_rate=error_rate):
                    rng = np.random.default_rng([mean_reads, int(error_rate * 1e4)])
                    sizes, true_distinct, sites, umis, reads = simulate_library(
                        rng, mean_reads, error_rate
                    )
                    keep, _ = uc.correct(sites, umis, reads, 8)
                    kept = np.bincount(sites[keep], minlength=len(sizes))
                    busy = sizes > 1_000
                    for group, bound in (
                        (~busy, 0.015),
                        (busy, 0.10 if (mean_reads, error_rate) == (25, 0.004) else 0.02),
                    ):
                        ratio = kept[group].sum() / true_distinct[group].sum()
                        if error_rate == 0:
                            self.assertGreaterEqual(ratio, 0.998)
                            self.assertLessEqual(ratio, 1)
                        else:
                            self.assertLess(abs(ratio - 1), bound)

    def test_site_errors_at_low_depth(self):
        # Redrawing zeros gives mean depths of two and five. Check errors
        # per site so overcounts cannot cancel undercounts across ends.
        for k, rate, limit in [(1, 0.0017, 0.02), (4, 0.0017, 0.018), (4, 0.004, 0.04)]:
            rng = np.random.default_rng([20261215, 1, k, int(rate * 10000)])
            size, truth, sites, umis, reads = simulate_library(rng, k, rate)
            keep, _ = uc.correct(sites, umis, reads, 8)
            observed = np.bincount(sites[keep], minlength=len(size))
            self.assertLess(np.abs(observed - truth)[size <= 1000].mean(), limit)
