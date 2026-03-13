import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    attn_implementation: str = field(
        default="flash_attention_2",
        metadata={
            "help": "Attention backend passed to from_pretrained(attn_implementation=...). Use sdpa/eager when flash-attn is unavailable (e.g., T4)."
        },
    )
    tune_mm_llm: bool = field(default=False)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)

@dataclass
class DataArguments:
    dataset_use: str = field(default="")
    eval_dataset_use: str = field(
        default="",
        metadata={
            "help": "Optional evaluation dataset name(s), using the same registration/sampling syntax as dataset_use."
        },
    )
    data_flatten: bool = field(default=False)
    data_packing: bool = field(default=False)
    base_interval: int = field(default=2)
    max_pixels: int = field(default=28 * 28 * 576)
    min_pixels: int = field(default=28 * 28 * 16)
    video_max_frames: Optional[int] = field(default=8)
    video_min_frames: Optional[int] = field(default=4)
    video_max_pixels: int = field(default=1024 * 28 * 28)
    video_min_pixels: int = field(default=256 * 28 * 28)
    video_fps: float = 2


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    auto_resume: bool = field(
        default=False,
        metadata={
            "help": "Whether to automatically resume from checkpoint-* found under output_dir. Default is False."
        },
    )
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None

    coco_sync_eval_enable: bool = field(
        default=False,
        metadata={"help": "Run blocking COCO-like eval after each save/checkpoint on rank0."},
    )
    coco_sync_eval_dataset_jsonl: Optional[str] = field(default=None)
    coco_sync_eval_dataset_root: Optional[str] = field(default=None)
    coco_sync_eval_device: str = field(default="cpu")
    coco_sync_eval_visible_devices: Optional[str] = field(default=None)
    coco_sync_eval_iou_thresholds: str = field(default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95")
    coco_sync_eval_limit: int = field(default=0)
    coco_sync_eval_max_new_tokens: int = field(default=1024)

    ## Lora config
    lora_enable: bool = field(default=False)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.0)
