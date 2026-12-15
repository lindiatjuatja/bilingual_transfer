import os
from typing import Union

from src.utils import get_model_output_relpath


def get_output_dir(model_path: str, output_dir: str) -> str:
    return os.path.join(output_dir, get_model_output_relpath(model_path))


def get_checkpoint_dirs(model_dir: str, checkpoint: int = None) -> list[str]:
    """Checkpoint dirs under model_dir. checkpoint: None = all, -1 = only the
    latest (final) one, otherwise only checkpoint-<checkpoint>."""
    model_dir = model_dir.rstrip("/")
    checkpoint_dirs = [
        os.path.join(model_dir, d) for d in os.listdir(model_dir)
        if os.path.isdir(os.path.join(model_dir, d)) and d.startswith("checkpoint-")
    ]
    if checkpoint is None:
        return checkpoint_dirs
    steps = {int(os.path.basename(d).removeprefix("checkpoint-")): d for d in checkpoint_dirs}
    if not steps:
        raise FileNotFoundError(f"No checkpoints found in {model_dir}")
    step = max(steps) if checkpoint == -1 else checkpoint
    if step not in steps:
        raise FileNotFoundError(f"No checkpoint-{step} in {model_dir}")
    return [steps[step]]


def parse_input_types(input_types: Union[list[str], str], allowed: list[str]) -> list[str]:
    """Comma-separated string (fire turns "a,b" into a tuple) -> validated list."""
    if isinstance(input_types, str):
        input_types = input_types.split(",")
    input_types = list(input_types)
    for input_type in input_types:
        if input_type not in allowed:
            raise ValueError(f"Invalid input type: {input_type!r} (expected one of {allowed}).")
    return input_types
