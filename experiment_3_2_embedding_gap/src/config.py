"""Experiment configuration: loads YAML, applies CLI overrides."""
import yaml
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ExpConfig:
    model_name: str
    model_type: str           # "causal_lm" | "encoder"
    output_dir: str
    category_ids: List[int]
    batch_size: int
    max_samples_per_category: Optional[int]
    context_mode: str         # "sentence" | "strong_sentence" | "target_only"
    representation_types: List[str]
    cache_dir: str = "/home/jiholee/workspace2/huggingface_cache"
    seed: int = 42
    data_path: str = "data/korean_typo_synthetic_8cat_4000.jsonl"


def _load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def build_config(args) -> ExpConfig:
    cfg: dict = {}

    if getattr(args, "config", None):
        cfg = _load_yaml(args.config)

    cli_overrides = {
        "model_name": getattr(args, "model_name", None),
        "model_type": getattr(args, "model_type", None),
        "output_dir": getattr(args, "output_dir", None),
        "max_samples_per_category": getattr(args, "max_samples_per_category", None),
        "batch_size": getattr(args, "batch_size", None),
        "context_mode": getattr(args, "context_mode", None),
        "cache_dir": getattr(args, "cache_dir", None),
        "seed": getattr(args, "seed", None),
        "data_path": getattr(args, "data_path", None),
    }

    category_ids_str = getattr(args, "category_ids", None)
    if category_ids_str:
        cli_overrides["category_ids"] = [int(x.strip()) for x in category_ids_str.split(",")]

    for key, val in cli_overrides.items():
        if val is not None:
            cfg[key] = val

    # Defaults for optional fields not in YAML
    cfg.setdefault("cache_dir", "/home/jiholee/workspace2/huggingface_cache")
    cfg.setdefault("seed", 42)
    cfg.setdefault("data_path", "data/korean_typo_synthetic_8cat_4000.jsonl")
    cfg.setdefault("max_samples_per_category", None)

    return ExpConfig(**cfg)
