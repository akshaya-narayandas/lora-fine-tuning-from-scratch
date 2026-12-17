"""Tests for the plain-list matrix helpers."""

import math
import unittest

from lora_scratch.matrix import (
    add_matrices,
    copy_matrix,
    dot,
    matmul,
    matvec,
    max_abs_difference,
    outer_product,
    scale_matrix,
    shape,
    transpose,
    validate_matrix,
    validate_vector,
    zeros,
)


class TestMatrixHelpers(unittest.TestCase):
    def test_matvec_known_result(self):
        self.assertEqual(matvec([[1, 2], [3, 4]], [5, 6]), [17.0, 39.0])

    def test_matmul_known_result(self):
        result = matmul([[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]])
        self.assertEqual(result, [[58.0, 64.0], [139.0, 154.0]])

    def test_transpose_and_double_transpose(self):
        matrix = [[1, 2, 3], [4, 5, 6]]
        self.assertEqual(transpose(matrix), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
        self.assertEqual(transpose(transpose(matrix)), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    def test_add_scale_and_outer_product(self):
        self.assertEqual(add_matrices([[1, 2]], [[10, 20]]), [[11.0, 22.0]])
        self.assertEqual(scale_matrix([[1, -2]], 0.5), [[0.5, -1.0]])
        self.assertEqual(outer_product([2, 3], [4, 5, 6]),
                         [[8.0, 10.0, 12.0], [12.0, 15.0, 18.0]])

    def test_dot_shape_and_max_abs_difference(self):
        self.assertEqual(dot([1, 2, 3], [4, 5, 6]), 32.0)
        self.assertEqual(shape([[1, 2, 3], [4, 5, 6]]), (2, 3))
        self.assertEqual(max_abs_difference([1.0, -2.0], [1.5, 2.0]), 4.0)

    def test_zeros_and_copy_independence(self):
        self.assertEqual(zeros(2, 3), [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        original = [[1.0, 2.0]]
        copied = copy_matrix(original)
        copied[0][0] = 99.0
        self.assertEqual(original, [[1.0, 2.0]])

    def test_ragged_matrix_rejected(self):
        with self.assertRaises(ValueError):
            validate_matrix([[1, 2], [3]])

    def test_empty_matrix_and_vector_rejected(self):
        with self.assertRaises(ValueError):
            validate_matrix([])
        with self.assertRaises(ValueError):
            validate_matrix([[]])
        with self.assertRaises(ValueError):
            validate_vector([])

    def test_non_numeric_bool_and_non_finite_rejected(self):
        for bad in ([[1, "x"]], [[True, 2]], [[math.inf, 2]], [[math.nan, 2]]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_matrix(bad)

    def test_dimension_mismatches_rejected(self):
        with self.assertRaises(ValueError):
            matvec([[1, 2]], [1, 2, 3])
        with self.assertRaises(ValueError):
            matmul([[1, 2]], [[1, 2]])
        with self.assertRaises(ValueError):
            add_matrices([[1, 2]], [[1], [2]])
        with self.assertRaises(ValueError):
            dot([1, 2], [1])

    def test_zeros_rejects_bad_dimensions(self):
        with self.assertRaises(ValueError):
            zeros(0, 3)
        with self.assertRaises(TypeError):
            zeros(2.5, 3)

    def test_scale_rejects_non_finite_factor(self):
        with self.assertRaises(ValueError):
            scale_matrix([[1.0]], math.inf)


if __name__ == "__main__":
    unittest.main()
