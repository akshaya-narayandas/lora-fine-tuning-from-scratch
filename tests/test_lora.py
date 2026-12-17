"""Tests for the LoRA layer, parameter-count math, and merging."""

import math
import random
import unittest

from lora_scratch.lora import (
    LoRALinear,
    full_fine_tuning_parameter_count,
    lora_parameter_count,
    parameter_reduction_percent,
)


def make_layer(**overrides):
    kwargs = dict(rank=2, alpha=4.0, seed=3)
    kwargs.update(overrides)
    base = [[0.1 * (i + 1) - 0.05 * j for j in range(4)] for i in range(3)]
    return LoRALinear(base, **kwargs)


class TestParameterCounts(unittest.TestCase):
    def test_full_fine_tuning_count_formula(self):
        self.assertEqual(full_fine_tuning_parameter_count(16, 12), 192)
        self.assertEqual(full_fine_tuning_parameter_count(4096, 4096), 16_777_216)

    def test_lora_count_formula(self):
        self.assertEqual(lora_parameter_count(16, 12, 2), 56)
        self.assertEqual(lora_parameter_count(4096, 4096, 8), 65_536)

    def test_reduction_percent_exact_values(self):
        self.assertAlmostEqual(
            parameter_reduction_percent(16, 12, 2), 70.8333333333, places=9
        )
        self.assertAlmostEqual(
            parameter_reduction_percent(4096, 4096, 8), 99.609375, places=12
        )

    def test_count_functions_reject_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            full_fine_tuning_parameter_count(0, 4)
        with self.assertRaises(TypeError):
            lora_parameter_count(4, 4, 1.5)
        with self.assertRaises(ValueError):
            lora_parameter_count(4, 8, 5)  # rank > min(d, k)

    def test_instance_parameter_counts(self):
        layer = make_layer()
        self.assertEqual(layer.full_parameter_count, 12)
        self.assertEqual(layer.trainable_parameter_count, 14)  # r*(d+k) = 2*7
        self.assertEqual((layer.d, layer.k, layer.rank), (3, 4, 2))


class TestLoRAForward(unittest.TestCase):
    def test_zero_init_b_gives_identity_adaptation(self):
        layer = make_layer()
        self.assertTrue(all(value == 0.0 for row in layer.B for value in row))
        self.assertTrue(
            all(value == 0.0 for row in layer.delta_weight() for value in row)
        )
        x = [1.0, -2.0, 0.5, 3.0]
        self.assertEqual(layer.forward(x), layer.base_forward(x))
        self.assertEqual(layer.adapter_forward(x), [0.0, 0.0, 0.0])

    def test_scaling_is_alpha_over_rank(self):
        layer = make_layer(alpha=6.0)
        self.assertEqual(layer.scaling, 3.0)

    def test_forward_matches_manual_computation(self):
        # W = I (2x2), r = 1, alpha = 2 -> scaling 2.
        # A = [[1, 2]], B = [[3], [4]]; x = [1, 1]
        # adapter = 2 * B (A x) = 2 * [3*3, 4*3] = [18, 24]; y = [19, 25].
        layer = LoRALinear(
            [[1, 0], [0, 1]], rank=1, alpha=2.0,
            a_init=[[1, 2]], b_init=[[3], [4]],
        )
        self.assertEqual(layer.forward([1.0, 1.0]), [19.0, 25.0])
        self.assertEqual(layer.delta_weight(), [[6.0, 12.0], [8.0, 16.0]])

    def test_deterministic_a_init_for_same_seed(self):
        self.assertEqual(make_layer(seed=11).A, make_layer(seed=11).A)
        self.assertNotEqual(make_layer(seed=11).A, make_layer(seed=12).A)

    def test_base_weight_is_copied_not_aliased(self):
        base = [[1.0, 0.0], [0.0, 1.0]]
        layer = LoRALinear(base, rank=1, alpha=1.0)
        base[0][0] = 99.0
        self.assertEqual(layer.base_weight[0][0], 1.0)
        returned = layer.base_weight
        returned[0][0] = -5.0
        self.assertEqual(layer.base_weight[0][0], 1.0)

    def test_input_validation(self):
        layer = make_layer()
        with self.assertRaises(ValueError):
            layer.forward([1.0, 2.0])  # wrong length
        with self.assertRaises(ValueError):
            layer.forward([1.0, math.inf, 0.0, 0.0])
        with self.assertRaises(ValueError):
            layer.forward([])


class TestMerge(unittest.TestCase):
    def test_merged_weight_equals_base_plus_delta(self):
        layer = LoRALinear(
            [[1, 2], [3, 4]], rank=1, alpha=2.0,
            a_init=[[0.5, -1.0]], b_init=[[2.0], [0.25]],
        )
        # scaling 2; delta = 2 * [[1, -2], [0.125, -0.25]]
        self.assertEqual(layer.merged_weight(), [[3.0, -2.0], [3.25, 3.5]])

    def test_merge_equivalence_on_seeded_inputs(self):
        layer = make_layer(
            b_init=[[0.3, -0.2], [0.1, 0.4], [-0.5, 0.2]]
        )
        rng = random.Random(42)
        for _ in range(25):
            x = [rng.gauss(0.0, 1.0) for _ in range(layer.k)]
            for adapted, merged in zip(layer.forward(x), layer.merged_forward(x)):
                self.assertAlmostEqual(adapted, merged, places=12)

    def test_merging_does_not_mutate_layer(self):
        layer = make_layer(b_init=[[0.3, -0.2], [0.1, 0.4], [-0.5, 0.2]])
        base_before = layer.base_weight
        a_before = [row[:] for row in layer.A]
        b_before = [row[:] for row in layer.B]
        layer.merged_weight()
        layer.merged_forward([1.0, 0.0, -1.0, 2.0])
        self.assertEqual(layer.base_weight, base_before)
        self.assertEqual(layer.A, a_before)
        self.assertEqual(layer.B, b_before)


class TestLoRAValidation(unittest.TestCase):
    def test_invalid_rank_rejected(self):
        base = [[1.0, 0.0], [0.0, 1.0]]
        for bad_rank in (0, -1, 3):
            with self.subTest(rank=bad_rank):
                with self.assertRaises(ValueError):
                    LoRALinear(base, rank=bad_rank, alpha=1.0)
        with self.assertRaises(TypeError):
            LoRALinear(base, rank=1.5, alpha=1.0)
        with self.assertRaises(TypeError):
            LoRALinear(base, rank=True, alpha=1.0)

    def test_invalid_alpha_rejected(self):
        base = [[1.0, 0.0], [0.0, 1.0]]
        for bad_alpha in (0.0, -2.0, math.inf, math.nan):
            with self.subTest(alpha=bad_alpha):
                with self.assertRaises(ValueError):
                    LoRALinear(base, rank=1, alpha=bad_alpha)

    def test_invalid_base_weight_rejected(self):
        with self.assertRaises(ValueError):
            LoRALinear([], rank=1, alpha=1.0)
        with self.assertRaises(ValueError):
            LoRALinear([[1.0, 2.0], [3.0]], rank=1, alpha=1.0)
        with self.assertRaises(ValueError):
            LoRALinear([[1.0, math.nan], [3.0, 4.0]], rank=1, alpha=1.0)

    def test_explicit_init_shape_mismatch_rejected(self):
        base = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        with self.assertRaises(ValueError):
            LoRALinear(base, rank=1, alpha=1.0, a_init=[[1.0, 2.0]])
        with self.assertRaises(ValueError):
            LoRALinear(base, rank=1, alpha=1.0, b_init=[[1.0], [2.0], [3.0]])


if __name__ == "__main__":
    unittest.main()
