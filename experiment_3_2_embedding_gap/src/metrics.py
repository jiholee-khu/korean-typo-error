"""Cosine-based embedding gap computation."""
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F


def get_representation(
    hs: torch.Tensor,          # (seq_len, hidden_dim) float32 CPU tensor
    align: Dict,               # output of align_span_to_tokens
    rep_type: str,
) -> Optional[torch.Tensor]:
    """Extract a single vector from hidden states for one representation type."""
    indices: List[int] = align["indices"]
    post_idx: Optional[int] = align.get("post_idx")

    if rep_type == "span_mean":
        if not indices:
            return None
        idx_t = torch.tensor(indices, dtype=torch.long)
        return hs[idx_t].mean(dim=0)

    elif rep_type == "span_last":
        if not indices:
            return None
        return hs[indices[-1]]

    elif rep_type == "post_span":
        if post_idx is not None:
            return hs[post_idx]
        if indices:
            return hs[indices[-1]]   # fallback: span_last
        return None

    return None


def cosine_gap(
    v1: torch.Tensor,
    v2: torch.Tensor,
) -> Tuple[float, float]:
    """Returns (cosine_similarity, gap) where gap = 1 - cosine_similarity."""
    v1 = v1.float().unsqueeze(0)
    v2 = v2.float().unsqueeze(0)
    cos_sim = F.cosine_similarity(v1, v2).item()
    return cos_sim, 1.0 - cos_sim
