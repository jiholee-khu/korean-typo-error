"""HuggingFace cache directory setup.

Must be called (or env vars set) before any transformers/HF import.
"""
import os

DEFAULT_CACHE_DIR = "/home/jiholee/workspace2/huggingface_cache"


def setup_hf_cache(cache_dir: str = DEFAULT_CACHE_DIR) -> str:
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_HUB_CACHE"] = os.path.join(cache_dir, "hub")
    os.environ["TRANSFORMERS_CACHE"] = os.path.join(cache_dir, "transformers")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return cache_dir
