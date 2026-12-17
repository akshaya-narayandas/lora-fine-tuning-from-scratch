"""Tests for synthetic-data generation and adapter-only training.

All data in these tests is synthetic and seeded; loss assertions describe
the toy synthetic regression task only.
"""

import math
import unittest

from lora_scratch.lora import LoRALinear
from lora_scratch.training import (
    compute_gradients,
    create_synthetic_task,
    mean_squared_error,
    train_adapter,
    train_step,
)


class TestSyntheticTask(unittest.TestCase):
    def test_shapes_and_determinism(self):
        model, dataset = create_synthetic_task(
            d=5, k=4, rank=2, n_samples=9, seed=13
        )
        self.assertEqual((model.d, model.k, model.rank), (5, 4, 2))
        self.assertEqual(len(dataset), 9)
        for x, target in dataset:
            self.assertEqual(len(x), 4)
            self.assertEqual(len(target), 5)
        _, again = create_synthetic_task(d=5, k=4, rank=2, n_samples=9, seed=13)
        self.assertEqual(dataset, again)

    def test_different_seed_gives_different_synthetic_data(self):
        _, first = create_synthetic_task(n_samples=4, seed=1)
        _, second = create_synthetic_task(n_samples=4, seed=2)
        self.assertNotEqual(first, second)

    def test_invalid_synthetic_task_arguments_rejected(self):
        with self.assertRaises(ValueError):
            create_synthetic_task(n_samples=0)
        with self.assertRaises(ValueError):
            create_synthetic_task(noise_std=-0.1)
        with self.assertRaises(ValueError):
            create_synthetic_task(d=3, k=3, rank=4)
        with self.assertRaises(TypeError):
            create_synthetic_task(seed="7")


class TestLossAndGradients(unittest.TestCase):
    def test_loss_is_zero_when_target_equals_base_output(self):
        layer = LoRALinear([[1.0, 2.0], [3.0, 4.0]], rank=1, alpha=1.0)
        x = [0.5, -1.0]
        dataset = [(x, layer.base_forward(x))]  # B is zero, so y == W x
        self.assertEqual(mean_squared_error(layer, dataset), 0.0)

    def test_loss_matches_manual_mse(self):
        layer = LoRALinear([[1.0, 0.0], [0.0, 1.0]], rank=1, alpha=1.0)
        # prediction [1, 2], target [0, 0] -> (1 + 4) / (1 example * 2 dims)
        self.assertEqual(mean_squared_error(layer, [([1.0, 2.0], [0.0, 0.0])]), 2.5)

    def test_gradient_shapes(self):
        model, dataset = create_synthetic_task(d=6, k=5, rank=2, n_samples=7, seed=5)
        grad_a, grad_b = compute_gradients(model, dataset)
        self.assertEqual((len(grad_a), len(grad_a[0])), (2, 5))
        self.assertEqual((len(grad_b), len(grad_b[0])), (6, 2))

    def test_gradients_match_finite_differences(self):
        # Non-zero B so that grad_A is non-trivial as well.
        layer = LoRALinear(
            [[0.2, -0.1, 0.3], [0.0, 0.4, -0.2]],
            rank=2, alpha=3.0,
            a_init=[[0.1, 0.2, -0.3], [0.4, -0.1, 0.2]],
            b_init=[[0.3, -0.2], [0.1, 0.5]],
        )
        dataset = [
            ([1.0, 0.0, -1.0], [0.5, -0.5]),
            ([0.2, 0.7, 0.1], [-0.3, 0.9]),
        ]
        grad_a, grad_b = compute_gradients(layer, dataset)
        eps = 1e-6
        for matrix, grad in ((layer.A, grad_a), (layer.B, grad_b)):
            for i, row in enumerate(matrix):
                for j in range(len(row)):
                    original = row[j]
                    row[j] = original + eps
                    loss_plus = mean_squared_error(layer, dataset)
                    row[j] = original - eps
                    loss_minus = mean_squared_error(layer, dataset)
                    row[j] = original
                    numeric = (loss_plus - loss_minus) / (2 * eps)
                    self.assertAlmostEqual(grad[i][j], numeric, places=5)

    def test_first_step_grad_a_is_zero_because_b_is_zero(self):
        model, dataset = create_synthetic_task(n_samples=8, seed=9)
        grad_a, grad_b = compute_gradients(model, dataset)
        self.assertTrue(all(v == 0.0 for row in grad_a for v in row))
        self.assertTrue(any(v != 0.0 for row in grad_b for v in row))


class TestTraining(unittest.TestCase):
    def test_loss_decreases_on_synthetic_task(self):
        model, dataset = create_synthetic_task(seed=7)  # demo configuration
        history = train_adapter(model, dataset, epochs=300, learning_rate=0.5)
        self.assertEqual(len(history), 301)
        self.assertLess(history[-1], history[0])
        self.assertLess(history[-1], 0.01)

    def test_training_updates_only_adapter_not_base(self):
        model, dataset = create_synthetic_task(n_samples=16, seed=4)
        base_before = model.base_weight
        a_before = [row[:] for row in model.A]
        train_adapter(model, dataset, epochs=25, learning_rate=0.5)
        self.assertEqual(model.base_weight, base_before)
        self.assertNotEqual(model.A, a_before)
        self.assertTrue(any(v != 0.0 for row in model.B for v in row))

    def test_train_step_returns_loss_before_update(self):
        model, dataset = create_synthetic_task(n_samples=10, seed=6)
        expected = mean_squared_error(model, dataset)
        returned = train_step(model, dataset, learning_rate=0.1)
        self.assertEqual(returned, expected)

    def test_merge_equivalence_after_training(self):
        model, dataset = create_synthetic_task(n_samples=20, seed=8)
        train_adapter(model, dataset, epochs=40, learning_rate=0.5)
        for x, _ in dataset[:5]:
            for adapted, merged in zip(model.forward(x), model.merged_forward(x)):
                self.assertAlmostEqual(adapted, merged, places=12)

    def test_invalid_learning_rate_and_epochs_rejected(self):
        model, dataset = create_synthetic_task(n_samples=4, seed=2)
        for bad_lr in (0.0, -0.1, math.inf, math.nan):
            with self.subTest(learning_rate=bad_lr):
                with self.assertRaises(ValueError):
                    train_adapter(model, dataset, epochs=1, learning_rate=bad_lr)
                with self.assertRaises(ValueError):
                    train_step(model, dataset, learning_rate=bad_lr)
        with self.assertRaises(ValueError):
            train_adapter(model, dataset, epochs=0, learning_rate=0.1)
        with self.assertRaises(TypeError):
            train_adapter(model, dataset, epochs=2.5, learning_rate=0.1)

    def test_malformed_dataset_rejected(self):
        model, _ = create_synthetic_task(d=4, k=3, rank=1, n_samples=2, seed=1)
        with self.assertRaises(ValueError):
            mean_squared_error(model, [])
        with self.assertRaises(ValueError):
            mean_squared_error(model, [([1.0, 2.0], [0.0] * 4)])  # input too short
        with self.assertRaises(ValueError):
            train_adapter(
                model, [([1.0, 2.0, 3.0], [0.0])], epochs=1, learning_rate=0.1
            )  # target too short
        with self.assertRaises(ValueError):
            compute_gradients(model, [([1.0, math.nan, 3.0], [0.0] * 4)])


if __name__ == "__main__":
    unittest.main()
