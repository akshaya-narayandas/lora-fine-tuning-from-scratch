# LoRA Fine-Tuning From Scratch

An educational, dependency-free implementation of **Low-Rank Adaptation
(LoRA)** for a single linear layer, written from scratch in pure Python
(standard library only — matrices are plain `list[list[float]]`, no NumPy).

> **Honest scope:** this is a from-scratch learning project. It does **not**
> load, wrap, or fine-tune any pretrained model, and it uses no real dataset.
> Every dataset, base weight, and loss number in this repository is
> **synthetic** (seeded and labelled as such), and the large-dimension
> parameter figures are exact arithmetic on hypothetical dimensions — no
> model of that size is built.

## What it does

For a frozen base weight `W` of shape `(d, k)` mapping an input `x` of
length `k` to an output of length `d`, LoRA learns two thin matrices instead
of updating `W`:

- `A` of shape `(r, k)` — down-projection, seeded Gaussian initialisation
- `B` of shape `(d, r)` — up-projection, **zero** initialisation

where `r` (the rank) is much smaller than `d` and `k`. The adapted forward
pass is:

```
y = W x + (alpha / r) * B (A x)
```

`alpha` is a fixed scaling hyperparameter, so the adapter contribution is
scaled by `alpha / r`. Because `B` starts at zero, the adapted layer
initially computes exactly `W x` — adaptation starts as the identity change.

This project implements, from scratch:

- **Matrix helpers** (`lora_scratch/matrix.py`) — validated matvec/matmul,
  transpose, outer product, etc. on plain Python lists, with eager shape,
  raggedness, and finiteness checks.
- **The adapter layer** (`lora_scratch/lora.py`) — `LoRALinear` with a frozen
  (deep-copied, never mutated) base weight, `alpha / r` scaling, exact
  trainable-parameter counting, and **merging**: folding the adapter into a
  single weight `W_merged = W + (alpha / r) * B A`.
- **Adapter-only training** (`lora_scratch/training.py`) — analytic
  gradients for `A` and `B` under mean-squared error (verified against
  finite differences in the tests) and a full-batch gradient-descent loop
  that updates **only** `A` and `B`, run on a seeded **synthetic**
  regression task.
- **A one-command demo** (`python -m lora_scratch.demo`) on synthetic data.

## Architecture

```mermaid
flowchart LR
    X["input x<br/>(length k)"] --> W["frozen base W<br/>(d x k) — never trained"]
    X --> A["A (r x k)<br/>seeded Gaussian init"]
    A --> H["hidden<br/>(length r)"]
    H --> B["B (d x r)<br/>zero init"]
    B --> S["scale by alpha / r"]
    W --> ADD(("+"))
    S --> ADD
    ADD --> Y["output y<br/>(length d)"]

    subgraph Training["training (synthetic data only)"]
        LOSS["MSE loss vs synthetic targets"] --> GRAD["analytic grad_A, grad_B"]
        GRAD --> GD["gradient descent<br/>updates A and B only"]
    end
    Y -.-> LOSS
    GD -.-> A
    GD -.-> B

    subgraph Merge["merge for inference"]
        MERGED["W_merged = W + (alpha/r) B A<br/>single (d x k) matrix"]
    end
    W -.-> MERGED
    B -.-> MERGED
```

## Parameter-count math (exact)

These are formulas, not measurements:

| | Trainable parameters |
|---|---|
| Full fine-tuning of `W` | `d * k` |
| LoRA adapter | `r * (d + k)` |

- Demo layer (`d=16, k=12, r=2`): 192 vs 56 parameters — **70.8333% fewer**.
- Illustrative exact math only (`d=4096, k=4096, r=8`; no such model is
  built): 16,777,216 vs 65,536 parameters — **99.609375% fewer**.

## How to run

Requires Python 3.11+. No dependencies to install.

```bash
# Demo (seeded synthetic data)
python -m lora_scratch.demo

# Tests — 44 tests, all passing
python -m unittest discover -s tests -v
```

## Example usage

```python
from lora_scratch import LoRALinear, parameter_reduction_percent

layer = LoRALinear([[1.0, 0.0], [0.0, 1.0]], rank=1, alpha=2.0,
                   a_init=[[1.0, 2.0]], b_init=[[3.0], [4.0]])
print(layer.forward([1.0, 1.0]))          # adapter forward: W x + (alpha/r) B A x
print(layer.merged_forward([1.0, 1.0]))   # merged forward:  W_merged x
print(f"{parameter_reduction_percent(4096, 4096, 8):.6f}%")
```

Real output of that snippet:

```text
[19.0, 25.0]
[19.0, 25.0]
99.609375%
```

Training on the synthetic task:

```python
from lora_scratch import create_synthetic_task, train_adapter

# Synthetic data only: seeded synthetic W + synthetic low-rank target update.
model, dataset = create_synthetic_task(
    d=16, k=12, rank=2, alpha=4.0, n_samples=48, seed=7, noise_std=0.01
)
history = train_adapter(model, dataset, epochs=300, learning_rate=0.5)
print(history[0], history[-1])  # synthetic MSE before / after training
```

## Demo output (real, captured)

Output of `python -m lora_scratch.demo` exactly as run:

```text
LoRA fine-tuning from scratch — synthetic-data demo
(educational implementation; no pretrained model or real data)

Adapter layer: d=16, k=12, rank r=2, alpha=4, scaling alpha/r=2
  full fine-tuning trainable parameters: d*k = 192
  LoRA trainable parameters:             r*(d+k) = 56
  exact parameter reduction:             70.8333% fewer

Illustrative exact math only (no such model is built): d=4096, k=4096, r=8
  full: 16,777,216 parameters; LoRA: 65,536 parameters; reduction 99.609375%

Synthetic regression task: 48 synthetic examples, seed=7, noise_std=0.01
  target = (frozen synthetic W + synthetic low-rank update) x + noise
Training only A and B (W frozen): epochs=300, learning_rate=0.5
  synthetic MSE before training: 2.619650
  synthetic MSE after training:  0.000094

Merge check: W_merged = W + (alpha/r) * B A
  max |adapter forward - merged forward| over 20 synthetic probe inputs: 8.882e-16
```

## Honest metrics

| Metric | Value | What it actually is |
|---|---|---|
| Parameter reduction, demo layer | 70.8333% fewer (192 → 56) | Exact formula arithmetic for `d=16, k=12, r=2` |
| Parameter reduction, illustrative size | 99.609375% fewer (16,777,216 → 65,536) | Exact formula arithmetic for hypothetical `d=4096, k=4096, r=8`; no such model is built |
| Synthetic MSE before training | 2.619650 | Measured on the seeded **synthetic** task (48 synthetic examples, seed=7, noise_std=0.01) |
| Synthetic MSE after training | 0.000094 | Same synthetic task, after 300 epochs of full-batch gradient descent at learning rate 0.5, training only `A` and `B` |
| Merge equivalence | max abs diff 8.882e-16 | Adapter vs merged forward over 20 synthetic probe inputs |

The synthetic target is `(W + B_true A_true) x + noise`, i.e. a low-rank
update of exactly the form the adapter can represent — so the loss going
near the noise floor shows the optimiser and gradients work, **not** that
anything generalises to real data or real models. No pretrained-model,
benchmark, or production claim is made anywhere in this project.

## Tests

44 `unittest` tests, all passing (`python -m unittest discover -s tests -v`),
covering:

- matrix helpers: known results, ragged/empty/non-finite rejection,
  dimension mismatches;
- parameter-count formulas and exact reduction percentages, invalid
  dimensions/rank/alpha;
- zero-init `B` giving identity adaptation, `alpha / r` scaling, a
  hand-computed forward pass, deterministic seeded init, base-weight
  copy/frozen semantics;
- merge equivalence (adapter vs merged forward) before and after training,
  and that merging does not mutate the layer;
- synthetic-data determinism and argument validation, hand-computed MSE,
  analytic gradients vs finite differences, the first-step `grad_A = 0`
  consequence of zero-init `B`;
- loss decreasing on the synthetic task, training updating only `A`/`B`,
  invalid learning rate/epochs, malformed datasets.

CI (`.github/workflows/ci.yml`) runs the test suite and the demo on
Python 3.11 and 3.12 on every push and pull request.

## Project layout

```text
lora_scratch/
  __init__.py    public API exports
  matrix.py      plain-list matrix helpers with validation
  lora.py        LoRALinear, parameter counting, merging
  training.py    synthetic task generation, gradients, gradient descent
  demo.py        python -m lora_scratch.demo
tests/
  test_matrix.py
  test_lora.py
  test_training.py
```

## Limitations

- **One linear layer, synthetic data only.** No transformer, no pretrained
  weights, no tokeniser, no real dataset — by design; this isolates the
  LoRA mechanism itself.
- **Pure Python lists.** Deliberately dependency-free and readable, so it is
  orders of magnitude slower than a tensor library and only practical at
  toy dimensions.
- **Full-batch gradient descent with a fixed learning rate.** No minibatching,
  momentum/Adam, learning-rate schedule, weight decay, or dropout (real
  LoRA training typically uses AdamW and often adapter dropout).
- **MSE regression only.** No cross-entropy/classification head, no
  multi-layer adapters, no adapter swapping/serving machinery.
- Rank is restricted to `1 <= r <= min(d, k)`, and inputs are validated
  eagerly (finite numbers only), which favours clarity over speed.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Akshaya Narayandas.
