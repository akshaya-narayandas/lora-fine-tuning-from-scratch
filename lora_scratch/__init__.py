"""LoRA fine-tuning from scratch: educational, synthetic-data-only, stdlib-only.

No pretrained model or external weights are used anywhere in this package.
"""

from .lora import (
    LoRALinear,
    full_fine_tuning_parameter_count,
    lora_parameter_count,
    parameter_reduction_percent,
)
from .training import (
    compute_gradients,
    create_synthetic_task,
    mean_squared_error,
    train_adapter,
    train_step,
)

__all__ = [
    "LoRALinear",
    "compute_gradients",
    "create_synthetic_task",
    "full_fine_tuning_parameter_count",
    "lora_parameter_count",
    "mean_squared_error",
    "parameter_reduction_percent",
    "train_adapter",
    "train_step",
]

__version__ = "0.1.0"
