"""Low-Rank Adaptation (LoRA) for a single linear layer, from scratch.

This is an educational, dependency-free reimplementation of the core LoRA
idea.  It is **not** a pretrained model and it loads no external weights:
the base weight ``W`` is whatever matrix the caller supplies (in the demo
and tests, a seeded synthetic matrix), and it stays frozen throughout.

Math
----
For a frozen base weight ``W`` of shape ``(d, k)`` — mapping an input
``x`` of length ``k`` to an output of length ``d`` — LoRA learns two thin
matrices instead of updating ``W`` itself:

* ``A`` with shape ``(r, k)``  (down-projection), seeded random init
* ``B`` with shape ``(d, r)``  (up-projection), zero init

where ``r`` (the *rank*) is much smaller than ``d`` and ``k``.  The adapted
forward pass is::

    y = W x + (alpha / r) * B (A x)

``alpha`` is a fixed scaling hyperparameter, so the adapter contribution is
scaled by ``alpha / r``.  Because ``B`` starts at zero, the adapted layer
initially computes exactly ``W x`` — adaptation starts as the identity
change, which the tests verify directly.

Parameter counts (exact arithmetic, no measurement involved):

* full fine-tuning of ``W``: ``d * k`` trainable parameters
* LoRA adapter:              ``r * (d + k)`` trainable parameters

Merging folds the adapter back into a single weight
``W_merged = W + (alpha / r) * B A`` so inference needs no extra branch;
:func:`LoRALinear.merged_weight` and the tests check that merged and
adapter forward passes agree to floating-point precision.
"""

from __future__ import annotations

import math
import random
from typing import Optional, Sequence

from .matrix import (
    Matrix,
    Vector,
    add_matrices,
    copy_matrix,
    matmul,
    matvec,
    scale_matrix,
    validate_matrix,
    validate_vector,
    zeros,
)


def _validate_dimension(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _validate_rank(rank: int, d: int, k: int) -> int:
    _validate_dimension("rank", rank)
    if rank > min(d, k):
        raise ValueError(
            f"rank must not exceed min(d, k) = {min(d, k)}, got {rank}"
        )
    return rank


def full_fine_tuning_parameter_count(d: int, k: int) -> int:
    """Exact trainable-parameter count for fully fine-tuning a ``d x k`` weight."""
    _validate_dimension("d", d)
    _validate_dimension("k", k)
    return d * k


def lora_parameter_count(d: int, k: int, rank: int) -> int:
    """Exact trainable-parameter count of a rank-``rank`` adapter: ``r*(d+k)``."""
    _validate_dimension("d", d)
    _validate_dimension("k", k)
    _validate_rank(rank, d, k)
    return rank * (d + k)


def parameter_reduction_percent(d: int, k: int, rank: int) -> float:
    """Exact percentage fewer trainable parameters for LoRA vs full tuning.

    Computed purely from the formulas above; for example
    ``parameter_reduction_percent(4096, 4096, 8)`` is ``99.609375`` because
    ``8 * (4096 + 4096) = 65,536`` versus ``4096 * 4096 = 16,777,216``.
    Those dimensions are illustrative arithmetic only — no model of that
    size is created or loaded anywhere in this project.
    """
    full = full_fine_tuning_parameter_count(d, k)
    adapter = lora_parameter_count(d, k, rank)
    return 100.0 * (1.0 - adapter / full)


class LoRALinear:
    """A frozen linear layer ``W`` plus a trainable low-rank adapter ``B A``.

    Args:
        base_weight: Frozen weight matrix ``W`` of shape ``(d, k)``.  It is
            deep-copied on construction and never mutated by training.
        rank: Adapter rank ``r``; must satisfy ``1 <= r <= min(d, k)``.
        alpha: Positive scaling hyperparameter; the adapter output is
            multiplied by ``alpha / r``.
        seed: Seed for the Gaussian initialisation of ``A`` (ignored when
            ``a_init`` is supplied).  ``B`` always starts at zero unless
            ``b_init`` is supplied.
        a_init: Optional explicit ``A`` matrix of shape ``(r, k)``.
        b_init: Optional explicit ``B`` matrix of shape ``(d, r)``.
    """

    def __init__(
        self,
        base_weight: Sequence[Sequence[float]],
        rank: int,
        alpha: float,
        *,
        seed: int = 0,
        a_init: Optional[Sequence[Sequence[float]]] = None,
        b_init: Optional[Sequence[Sequence[float]]] = None,
    ) -> None:
        self._base_weight: Matrix = validate_matrix(base_weight, name="base_weight")
        self.d: int = len(self._base_weight)
        self.k: int = len(self._base_weight[0])
        self.rank: int = _validate_rank(rank, self.d, self.k)

        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, (int, float))
            or not math.isfinite(float(alpha))
            or float(alpha) <= 0.0
        ):
            raise ValueError(f"alpha must be a positive finite number, got {alpha!r}")
        self.alpha: float = float(alpha)

        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an integer, got {seed!r}")

        if a_init is None:
            rng = random.Random(seed)
            # Small Gaussian init for A (std 1/sqrt(k)); B is zero, so the
            # product B A — and therefore the initial adaptation — is zero.
            std = 1.0 / math.sqrt(self.k)
            self.A: Matrix = [
                [rng.gauss(0.0, std) for _ in range(self.k)]
                for _ in range(self.rank)
            ]
        else:
            self.A = validate_matrix(a_init, name="a_init")
            if len(self.A) != self.rank or len(self.A[0]) != self.k:
                raise ValueError(
                    f"a_init must have shape ({self.rank}, {self.k}), got "
                    f"({len(self.A)}, {len(self.A[0])})"
                )

        if b_init is None:
            self.B: Matrix = zeros(self.d, self.rank)
        else:
            self.B = validate_matrix(b_init, name="b_init")
            if len(self.B) != self.d or len(self.B[0]) != self.rank:
                raise ValueError(
                    f"b_init must have shape ({self.d}, {self.rank}), got "
                    f"({len(self.B)}, {len(self.B[0])})"
                )

    # -- introspection ----------------------------------------------------

    @property
    def scaling(self) -> float:
        """The adapter scaling factor ``alpha / r``."""
        return self.alpha / self.rank

    @property
    def base_weight(self) -> Matrix:
        """A copy of the frozen base weight ``W`` (shape ``(d, k)``)."""
        return copy_matrix(self._base_weight)

    @property
    def trainable_parameter_count(self) -> int:
        """Exact number of trainable adapter parameters, ``r * (d + k)``."""
        return lora_parameter_count(self.d, self.k, self.rank)

    @property
    def full_parameter_count(self) -> int:
        """Exact number of parameters full fine-tuning would train, ``d * k``."""
        return full_fine_tuning_parameter_count(self.d, self.k)

    # -- forward paths ------------------------------------------------------

    def _checked_input(self, x: Sequence[float]) -> Vector:
        vec = validate_vector(x, name="x")
        if len(vec) != self.k:
            raise ValueError(f"x must have length {self.k}, got {len(vec)}")
        return vec

    def base_forward(self, x: Sequence[float]) -> Vector:
        """Return ``W x`` using only the frozen base weight."""
        vec = self._checked_input(x)
        # W was validated at construction, so multiply directly instead of
        # re-validating the whole matrix on every call.
        return [
            sum(row[j] * vec[j] for j in range(self.k))
            for row in self._base_weight
        ]

    def adapter_forward(self, x: Sequence[float]) -> Vector:
        """Return the adapter contribution ``(alpha / r) * B (A x)``."""
        vec = self._checked_input(x)
        hidden = [
            sum(row[j] * vec[j] for j in range(self.k)) for row in self.A
        ]  # length r
        return [
            self.scaling
            * sum(row[j] * hidden[j] for j in range(self.rank))
            for row in self.B
        ]  # length d

    def forward(self, x: Sequence[float]) -> Vector:
        """Return the adapted output ``W x + (alpha / r) * B (A x)``."""
        vec = self._checked_input(x)
        hidden = [
            sum(row[j] * vec[j] for j in range(self.k)) for row in self.A
        ]
        scaling = self.scaling
        return [
            sum(self._base_weight[i][j] * vec[j] for j in range(self.k))
            + scaling * sum(self.B[i][j] * hidden[j] for j in range(self.rank))
            for i in range(self.d)
        ]

    __call__ = forward

    # -- merging ------------------------------------------------------------

    def delta_weight(self) -> Matrix:
        """Return the adapter's weight update ``(alpha / r) * B A`` (shape ``(d, k)``)."""
        return scale_matrix(matmul(self.B, self.A), self.scaling)

    def merged_weight(self) -> Matrix:
        """Return ``W + (alpha / r) * B A`` as a single ``(d, k)`` matrix.

        Folding the adapter into the base weight ("merging") removes the
        extra branch at inference time.  This method does not mutate the
        layer; the frozen ``W`` and the adapter remain available unchanged.
        """
        return add_matrices(self._base_weight, self.delta_weight())

    def merged_forward(self, x: Sequence[float]) -> Vector:
        """Return ``W_merged x``; must equal :meth:`forward` up to float error."""
        vec = validate_vector(x, name="x")
        if len(vec) != self.k:
            raise ValueError(f"x must have length {self.k}, got {len(vec)}")
        return matvec(self.merged_weight(), vec)

    def __repr__(self) -> str:
        return (
            f"LoRALinear(d={self.d}, k={self.k}, rank={self.rank}, "
            f"alpha={self.alpha:g}, scaling={self.scaling:g})"
        )
