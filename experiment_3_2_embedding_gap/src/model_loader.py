"""Load tokenizer and model according to model_type."""
import sys
from typing import Tuple

import torch
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForCausalLM,
    PreTrainedTokenizerBase,
    PreTrainedModel,
)

from .config import ExpConfig


def _detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(cfg: ExpConfig) -> Tuple[PreTrainedTokenizerBase, PreTrainedModel, int]:
    """
    Returns (tokenizer, model, num_transformer_layers).
    num_transformer_layers = len(model.hidden_states) - 1 at inference time,
    but we derive it here from the model config.
    """
    cache_dir = cfg.cache_dir
    model_name = cfg.model_name
    device = _detect_device()

    print(f"[model] Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        use_fast=True,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if cfg.model_type == "causal_lm":
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        print(f"[model] Loading causal LM: {model_name} | dtype={dtype} | device_map=auto")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                torch_dtype=dtype,
                device_map="auto",
                trust_remote_code=True,
            )
        except (RuntimeError, ValueError) as e:
            print(f"[model] device_map=auto failed ({e}), falling back to cpu load")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            )
            model = model.to(device)

        num_layers = model.config.num_hidden_layers

    elif cfg.model_type == "encoder":
        dtype = torch.float32
        print(f"[model] Loading encoder: {model_name} | device={device}")
        model = AutoModel.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        model = model.to(device)
        num_layers = model.config.num_hidden_layers

    else:
        print(f"[ERROR] Unknown model_type: {cfg.model_type}", file=sys.stderr)
        sys.exit(1)

    model.eval()
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] Loaded {model_name} ({total_params:.0f}M params, {num_layers} transformer layers)")
    return tokenizer, model, num_layers
