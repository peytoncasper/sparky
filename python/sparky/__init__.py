"""First-token draft for dense Llama and Qwen models."""

from .calibrator import ProviderPlattCalibrator, bucket_key
from .prompt import (
    CAT_TO_ROUTE,
    build_deepseek_prompt,
    classify_deepseek_outcome,
    clip_head_tail,
    effective_sub_provider,
    is_ambiguous_provider,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CAT_TO_ROUTE",
    "ProviderPlattCalibrator",
    "bucket_key",
    "build_deepseek_prompt",
    "classify_deepseek_outcome",
    "clip_head_tail",
    "effective_sub_provider",
    "is_ambiguous_provider",
]
