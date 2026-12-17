"""One-command demo: ``python -m lora_scratch.demo``.

Everything printed here is either exact parameter-count arithmetic or a
measurement on a seeded *synthetic* regression task.  No pretrained model,
real dataset, or external weights are involved.
"""

from __future__ import annotations

import random

from .lora import (
    full_fine_tuning_parameter_count,
    lora_parameter_count,
    parameter_reduction_percent,
)
from .matrix import max_abs_difference
from .training import create_synthetic_task, train_adapter

# Demo configuration (synthetic task; fixed so the output is reproducible).
D = 16
K = 12
RANK = 2
ALPHA = 4.0
N_SAMPLES = 48
SEED = 7
EPOCHS = 300
LEARNING_RATE = 0.5
NOISE_STD = 0.01


def main() -> None:
    print("LoRA fine-tuning from scratch — synthetic-data demo")
    print("(educational implementation; no pretrained model or real data)")
    print()

    print(f"Adapter layer: d={D}, k={K}, rank r={RANK}, alpha={ALPHA:g}, "
          f"scaling alpha/r={ALPHA / RANK:g}")
    full = full_fine_tuning_parameter_count(D, K)
    adapter = lora_parameter_count(D, K, RANK)
    reduction = parameter_reduction_percent(D, K, RANK)
    print(f"  full fine-tuning trainable parameters: d*k = {full}")
    print(f"  LoRA trainable parameters:             r*(d+k) = {adapter}")
    print(f"  exact parameter reduction:             {reduction:.4f}% fewer")
    print()

    # Illustrative exact arithmetic at a larger hypothetical size.  No model
    # of this size is created; this only evaluates the counting formulas.
    big_d, big_k, big_r = 4096, 4096, 8
    print(f"Illustrative exact math only (no such model is built): "
          f"d={big_d}, k={big_k}, r={big_r}")
    print(f"  full: {full_fine_tuning_parameter_count(big_d, big_k):,} parameters; "
          f"LoRA: {lora_parameter_count(big_d, big_k, big_r):,} parameters; "
          f"reduction {parameter_reduction_percent(big_d, big_k, big_r):.6f}%")
    print()

    model, dataset = create_synthetic_task(
        d=D, k=K, rank=RANK, alpha=ALPHA, n_samples=N_SAMPLES,
        seed=SEED, noise_std=NOISE_STD,
    )
    print(f"Synthetic regression task: {N_SAMPLES} synthetic examples, "
          f"seed={SEED}, noise_std={NOISE_STD}")
    print("  target = (frozen synthetic W + synthetic low-rank update) x + noise")
    history = train_adapter(
        model, dataset, epochs=EPOCHS, learning_rate=LEARNING_RATE
    )
    print(f"Training only A and B (W frozen): epochs={EPOCHS}, "
          f"learning_rate={LEARNING_RATE}")
    print(f"  synthetic MSE before training: {history[0]:.6f}")
    print(f"  synthetic MSE after training:  {history[-1]:.6f}")
    print()

    # Merge equivalence on fresh synthetic probe inputs.
    rng = random.Random(SEED + 100)
    worst = 0.0
    for _ in range(20):
        probe = [rng.gauss(0.0, 1.0) for _ in range(K)]
        worst = max(
            worst,
            max_abs_difference(model.forward(probe), model.merged_forward(probe)),
        )
    print("Merge check: W_merged = W + (alpha/r) * B A")
    print(f"  max |adapter forward - merged forward| over 20 synthetic "
          f"probe inputs: {worst:.3e}")


if __name__ == "__main__":
    main()
