"""Small dense-matrix helpers built on plain Python lists.

Matrices are ``list[list[float]]`` in row-major order and vectors are
``list[float]``.  Everything here uses only the standard library; there is
deliberately no NumPy (or any other third-party) dependency, so every
operation in the project can be read and traced by hand.

Conventions
-----------
* A matrix with shape ``(rows, cols)`` maps a vector of length ``cols`` to a
  vector of length ``rows``.
* Inputs are validated eagerly: empty, ragged, non-numeric, boolean, or
  non-finite values raise :class:`ValueError` / :class:`TypeError` instead of
  silently producing nonsense.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]


def _is_number(value: object) -> bool:
    """Return True for real, finite numbers (booleans are not numbers here)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_vector(vector: Sequence[float], *, name: str = "vector") -> Vector:
    """Validate ``vector`` and return a defensive ``list[float]`` copy."""
    if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
        raise TypeError(f"{name} must be a sequence of numbers")
    if len(vector) == 0:
        raise ValueError(f"{name} must not be empty")
    result: Vector = []
    for index, value in enumerate(vector):
        if not _is_number(value):
            raise ValueError(
                f"{name}[{index}] must be a finite number, got {value!r}"
            )
        result.append(float(value))
    return result


def validate_matrix(matrix: Sequence[Sequence[float]], *, name: str = "matrix") -> Matrix:
    """Validate ``matrix`` and return a defensive ``list[list[float]]`` copy.

    Raises:
        TypeError: if ``matrix`` or one of its rows is not a sequence.
        ValueError: if the matrix is empty, ragged, or contains a
            non-numeric / non-finite entry.
    """
    if isinstance(matrix, (str, bytes)) or not isinstance(matrix, Sequence):
        raise TypeError(f"{name} must be a sequence of rows")
    if len(matrix) == 0:
        raise ValueError(f"{name} must have at least one row")
    result: Matrix = []
    width: int | None = None
    for row_index, row in enumerate(matrix):
        checked = validate_vector(row, name=f"{name}[{row_index}]")
        if width is None:
            width = len(checked)
        elif len(checked) != width:
            raise ValueError(
                f"{name} is ragged: row 0 has {width} columns but "
                f"row {row_index} has {len(checked)}"
            )
        result.append(checked)
    return result


def shape(matrix: Sequence[Sequence[float]]) -> Tuple[int, int]:
    """Return ``(rows, cols)`` for a validated matrix."""
    checked = validate_matrix(matrix)
    return len(checked), len(checked[0])


def zeros(rows: int, cols: int) -> Matrix:
    """Return a ``rows`` x ``cols`` matrix of zeros."""
    for label, value in (("rows", rows), ("cols", cols)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{label} must be an integer, got {value!r}")
        if value <= 0:
            raise ValueError(f"{label} must be positive, got {value}")
    return [[0.0] * cols for _ in range(rows)]


def copy_matrix(matrix: Sequence[Sequence[float]]) -> Matrix:
    """Return an independent copy of ``matrix``."""
    return validate_matrix(matrix)


def transpose(matrix: Sequence[Sequence[float]]) -> Matrix:
    """Return the transpose of ``matrix``."""
    checked = validate_matrix(matrix)
    return [list(column) for column in zip(*checked)]


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the dot product of two equal-length vectors."""
    a = validate_vector(left, name="left")
    b = validate_vector(right, name="right")
    if len(a) != len(b):
        raise ValueError(
            f"dot product needs equal lengths, got {len(a)} and {len(b)}"
        )
    return sum(x * y for x, y in zip(a, b))


def matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> Vector:
    """Return ``matrix @ vector``."""
    checked = validate_matrix(matrix)
    vec = validate_vector(vector)
    if len(checked[0]) != len(vec):
        raise ValueError(
            f"matrix has {len(checked[0])} columns but vector has "
            f"length {len(vec)}"
        )
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in checked]


def matmul(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> Matrix:
    """Return the matrix product ``left @ right``."""
    a = validate_matrix(left, name="left")
    b = validate_matrix(right, name="right")
    if len(a[0]) != len(b):
        raise ValueError(
            f"cannot multiply {len(a)}x{len(a[0])} by {len(b)}x{len(b[0])}: "
            "inner dimensions differ"
        )
    b_columns = transpose(b)
    return [
        [sum(row[k] * col[k] for k in range(len(col))) for col in b_columns]
        for row in a
    ]


def add_matrices(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> Matrix:
    """Return the element-wise sum of two same-shape matrices."""
    a = validate_matrix(left, name="left")
    b = validate_matrix(right, name="right")
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise ValueError(
            f"shape mismatch for addition: {len(a)}x{len(a[0])} vs "
            f"{len(b)}x{len(b[0])}"
        )
    return [[x + y for x, y in zip(row_a, row_b)] for row_a, row_b in zip(a, b)]


def scale_matrix(matrix: Sequence[Sequence[float]], factor: float) -> Matrix:
    """Return ``factor * matrix``."""
    if not _is_number(factor):
        raise ValueError(f"factor must be a finite number, got {factor!r}")
    checked = validate_matrix(matrix)
    return [[float(factor) * value for value in row] for row in checked]


def outer_product(left: Sequence[float], right: Sequence[float]) -> Matrix:
    """Return the outer product ``left x right`` as a matrix."""
    a = validate_vector(left, name="left")
    b = validate_vector(right, name="right")
    return [[x * y for y in b] for x in a]


def max_abs_difference(
    left: Sequence[float], right: Sequence[float]
) -> float:
    """Return ``max(|left[i] - right[i]|)`` for equal-length vectors."""
    a = validate_vector(left, name="left")
    b = validate_vector(right, name="right")
    if len(a) != len(b):
        raise ValueError(
            f"vectors must have equal lengths, got {len(a)} and {len(b)}"
        )
    return max(abs(x - y) for x, y in zip(a, b))
