"""Gradient-descent training of *only* the LoRA adapter, on synthetic data.

Everything in this module is synthetic and labelled as such: the dataset is
generated from a seeded random number generator, the "true" target mapping
is a frozen synthetic base weight plus a known synthetic low-rank update,
and the loss numbers produced here describe that toy regression task only.
No pretrained model, real dataset, or external weight is involved anywhere.

Loss and gradients
------------------
For a batch of ``N`` examples the loss is the mean squared error averaged
over examples and output dimensions::

    L = (1 / (N * d)) * sum_i || y_i - target_i ||^2

With ``e_i = y_i - target_i`` and ``s = alpha / r``, the analytic gradients
for one example (before the ``1 / N`` batch average) are::

    dL/dy   = 2 e_i / d
    grad_B += s * outer(dL/dy, A x_i)
    grad_A += s * outer(B^T dL/dy, x_i)

Note the classic LoRA consequence of zero-initialising ``B``: on the very
first step ``grad_A`` is exactly zero (because it is multiplied by ``B``),
while ``grad_B`` is not — so ``B`` moves first and ``A`` starts learning
from the second step onward.  The tests check both the gradients (against
finite differences) and this behaviour.  The frozen base weight ``W`` is
never touched by the optimiser.
"""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

from .lora import LoRALinear
from .matrix import Matrix, Vector, matvec, validate_vector, zeros

# One synthetic example: (input vector of length k, target vector of length d).
Example = Tuple[Vector, Vector]
Dataset = List[Example]


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _validate_learning_rate(learning_rate: float) -> float:
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or float(learning_rate) <= 0.0
    ):
        raise ValueError(
            f"learning_rate must be a positive finite number, got {learning_rate!r}"
        )
    return float(learning_rate)


def create_synthetic_task(
    *,
    d: int = 16,
    k: int = 12,
    rank: int = 2,
    alpha: float = 4.0,
    n_samples: int = 48,
    seed: int = 7,
    noise_std: float = 0.01,
) -> Tuple[LoRALinear, Dataset]:
    """Create a seeded synthetic regression task and an untrained adapter.

    A synthetic frozen base weight ``W`` (entries ~ N(0, 1/k)) and a known
    synthetic low-rank update ``B_true @ A_true`` define the target mapping
    ``target = (W + B_true A_true) x + noise`` for Gaussian inputs ``x``.
    The returned :class:`LoRALinear` starts from ``W`` with a zero ``B``, so
    training has to discover a low-rank correction of exactly the form LoRA
    can represent.  All data here is synthetic, generated from ``seed``.
    """
    _validate_positive_int("d", d)
    _validate_positive_int("k", k)
    _validate_positive_int("n_samples", n_samples)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer, got {seed!r}")
    if (
        isinstance(noise_std, bool)
        or not isinstance(noise_std, (int, float))
        or not math.isfinite(float(noise_std))
        or float(noise_std) < 0.0
    ):
        raise ValueError(
            f"noise_std must be a non-negative finite number, got {noise_std!r}"
        )

    rng = random.Random(seed)
    base_std = 1.0 / math.sqrt(k)
    base_weight: Matrix = [
        [rng.gauss(0.0, base_std) for _ in range(k)] for _ in range(d)
    ]
    # The synthetic "true" low-rank update the adapter must learn.  Its rank
    # equals the adapter rank, so the task is representable by construction.
    # (rank itself is validated by LoRALinear below.)
    true_rank = rank
    if isinstance(true_rank, bool) or not isinstance(true_rank, int) or true_rank <= 0:
        raise ValueError(f"rank must be a positive integer, got {rank!r}")
    a_true: Matrix = [
        [rng.gauss(0.0, 0.5) for _ in range(k)] for _ in range(true_rank)
    ]
    b_true: Matrix = [
        [rng.gauss(0.0, 0.5) for _ in range(true_rank)] for _ in range(d)
    ]

    model = LoRALinear(base_weight, rank=rank, alpha=alpha, seed=seed + 1)

    dataset: Dataset = []
    for _ in range(n_samples):
        x = [rng.gauss(0.0, 1.0) for _ in range(k)]
        base_out = matvec(base_weight, x)
        hidden = matvec(a_true, x)
        delta_out = matvec(b_true, hidden)
        target = [
            base_out[i] + delta_out[i] + rng.gauss(0.0, float(noise_std))
            for i in range(d)
        ]
        dataset.append((x, target))
    return model, dataset


def _validate_dataset(model: LoRALinear, dataset: Sequence[Example]) -> Dataset:
    if isinstance(dataset, (str, bytes)) or not isinstance(dataset, Sequence):
        raise TypeError("dataset must be a sequence of (input, target) pairs")
    if len(dataset) == 0:
        raise ValueError("dataset must not be empty")
    checked: Dataset = []
    for index, example in enumerate(dataset):
        if not isinstance(example, (tuple, list)) or len(example) != 2:
            raise ValueError(
                f"dataset[{index}] must be an (input, target) pair"
            )
        x = validate_vector(example[0], name=f"dataset[{index}] input")
        target = validate_vector(example[1], name=f"dataset[{index}] target")
        if len(x) != model.k:
            raise ValueError(
                f"dataset[{index}] input must have length {model.k}, "
                f"got {len(x)}"
            )
        if len(target) != model.d:
            raise ValueError(
                f"dataset[{index}] target must have length {model.d}, "
                f"got {len(target)}"
            )
        checked.append((x, target))
    return checked


def _mse_unchecked(model: LoRALinear, checked: Dataset) -> float:
    total = 0.0
    for x, target in checked:
        prediction = model.forward(x)
        total += sum((p - t) ** 2 for p, t in zip(prediction, target))
    return total / (len(checked) * model.d)


def mean_squared_error(model: LoRALinear, dataset: Sequence[Example]) -> float:
    """Return the synthetic-task MSE of ``model`` over ``dataset``.

    Averaged over examples and output dimensions (see module docstring).
    """
    return _mse_unchecked(model, _validate_dataset(model, dataset))


def compute_gradients(
    model: LoRALinear, dataset: Sequence[Example]
) -> Tuple[Matrix, Matrix]:
    """Return analytic ``(grad_A, grad_B)`` of the MSE loss over ``dataset``.

    Only adapter gradients exist — the frozen base weight has none, by
    design.  Shapes match ``model.A`` ``(r, k)`` and ``model.B`` ``(d, r)``.
    """
    return _gradients_unchecked(model, _validate_dataset(model, dataset))


def _gradients_unchecked(
    model: LoRALinear, checked: Dataset
) -> Tuple[Matrix, Matrix]:
    grad_a = zeros(model.rank, model.k)
    grad_b = zeros(model.d, model.rank)
    scale = model.scaling
    normaliser = 1.0 / (len(checked) * model.d)

    for x, target in checked:
        hidden = [
            sum(row[j] * x[j] for j in range(model.k)) for row in model.A
        ]  # A x, length r
        prediction = model.forward(x)
        # dL/dy for this example, including the batch/output averaging.
        grad_y = [
            2.0 * (prediction[i] - target[i]) * normaliser
            for i in range(model.d)
        ]
        # grad_B += s * outer(grad_y, A x)
        for i in range(model.d):
            coefficient = scale * grad_y[i]
            row = grad_b[i]
            for j in range(model.rank):
                row[j] += coefficient * hidden[j]
        # grad_A += s * outer(B^T grad_y, x)
        grad_hidden = [
            sum(model.B[i][j] * grad_y[i] for i in range(model.d))
            for j in range(model.rank)
        ]
        for j in range(model.rank):
            coefficient = scale * grad_hidden[j]
            row = grad_a[j]
            for t in range(model.k):
                row[t] += coefficient * x[t]
    return grad_a, grad_b


def train_step(
    model: LoRALinear, dataset: Sequence[Example], learning_rate: float
) -> float:
    """Run one full-batch gradient-descent step on ``A`` and ``B`` only.

    Returns the loss *before* the update.  The frozen base weight ``W`` is
    never modified.
    """
    lr = _validate_learning_rate(learning_rate)
    checked = _validate_dataset(model, dataset)
    loss_before = _mse_unchecked(model, checked)
    _apply_gradient_step(model, checked, lr)
    return loss_before


def _apply_gradient_step(model: LoRALinear, checked: Dataset, lr: float) -> None:
    grad_a, grad_b = _gradients_unchecked(model, checked)
    for j in range(model.rank):
        for t in range(model.k):
            model.A[j][t] -= lr * grad_a[j][t]
    for i in range(model.d):
        for j in range(model.rank):
            model.B[i][j] -= lr * grad_b[i][j]


def train_adapter(
    model: LoRALinear,
    dataset: Sequence[Example],
    *,
    epochs: int,
    learning_rate: float,
) -> List[float]:
    """Train only the adapter for ``epochs`` full-batch steps.

    Returns the loss history of length ``epochs + 1``: the initial loss,
    then the loss after each epoch.  Raises on a non-positive epoch count
    or learning rate, and on malformed data — before changing any parameter
    in the epoch/learning-rate cases.
    """
    _validate_positive_int("epochs", epochs)
    lr = _validate_learning_rate(learning_rate)
    checked = _validate_dataset(model, dataset)
    history = [_mse_unchecked(model, checked)]
    for _ in range(epochs):
        _apply_gradient_step(model, checked, lr)
        history.append(_mse_unchecked(model, checked))
    return history
