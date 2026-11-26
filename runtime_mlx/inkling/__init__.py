"""Apple Silicon MLX runtime for packed Inkling-2-Mini models and DSpark / DFlash 2 speculative decoding."""

from .dflash2 import DYNAMIC_TREE_WIDTHS, DFlash2DrafterMLX, quantize_dflash2_to_4bit
from .drafter import DSparkDrafterMLX, load_drafter, quantize_mtp_to_4bit, resolve_drafter_files
from .generate import PromptCache, generate_dspark, generate_serial, stream_dspark, stream_serial
from .model import Inkling2Cache, Inkling2Config, Inkling2LoopPackedMLX, Inkling2MLXModel, load_inkling
from .vision import Inkling2VisionMLX, VisionConfig, fetch_vision_weights, preprocess_images, quantize_vision_weights

__all__ = [
    "DFlash2DrafterMLX",
    "DSparkDrafterMLX",
    "DYNAMIC_TREE_WIDTHS",
    "Inkling2Cache",
    "Inkling2Config",
    "Inkling2LoopPackedMLX",
    "Inkling2MLXModel",
    "Inkling2VisionMLX",
    "PromptCache",
    "VisionConfig",
    "fetch_vision_weights",
    "generate_dspark",
    "generate_serial",
    "load_drafter",
    "load_inkling",
    "preprocess_images",
    "quantize_dflash2_to_4bit",
    "quantize_mtp_to_4bit",
    "quantize_vision_weights",
    "resolve_drafter_files",
    "stream_dspark",
    "stream_serial",
]
