"""
A01 - Cross-Attention Fusion Architecture
Implements standard multi-head cross-attention for compatible multimodal medical text and image feature embeddings.
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    F = None
    HAS_TORCH = False


def check_cross_attention_availability() -> Dict[str, Any]:
    return {
        "algorithm_id": "A01",
        "name": "Cross-Attention Fusion",
        "has_torch": HAS_TORCH,
        "weights_available": False,  # Pretrained clinical weights are external/licensed
        "status": "model_weights_required",
        "architecture_operational": True,
        "reason": "Standard cross-attention architecture operational for deterministic validation. Clinical weights required for task-specific deployment.",
    }


class CrossAttentionModule:
    """
    Modular cross-attention engine. Uses PyTorch when available,
    with a pure-Python/numerical fallback for deterministic test environments without GPU/torch.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        d_model: Optional[int] = None,
        n_heads: Optional[int] = None,
    ):
        self.embed_dim = d_model if d_model is not None else embed_dim
        self.num_heads = n_heads if n_heads is not None else num_heads
        self.d_k = max(1, self.embed_dim // max(1, self.num_heads))

        if HAS_TORCH:
            self._torch_layer = nn.MultiheadAttention(
                embed_dim=self.embed_dim, num_heads=self.num_heads, batch_first=True
            )
            self._proj_text = nn.Linear(self.embed_dim, self.embed_dim)
            self._proj_image = nn.Linear(self.embed_dim, self.embed_dim)
            self._layer_norm = nn.LayerNorm(self.embed_dim)
        else:
            self._torch_layer = None

    def forward(
        self,
        queries: List[List[float]],
        keys: List[List[float]],
        values: Optional[List[List[float]]] = None,
    ) -> List[List[float]]:
        """Direct forward pass returning fused embeddings [seq_q, embed_dim]."""
        res = self.fuse_features(queries, values if values is not None else keys)
        return res["fused_embedding"]

    def fuse_features(
        self,
        text_features: List[List[float]],
        image_features: List[List[float]],
        attention_mask: Optional[List[List[float]]] = None,
    ) -> Dict[str, Any]:
        """
        Executes bidirectional or text-to-image cross-attention fusion.
        Returns fused feature vectors and attention weights.
        """
        if HAS_TORCH and torch is not None:
            t_tensor = torch.tensor([text_features], dtype=torch.float32)
            i_tensor = torch.tensor([image_features], dtype=torch.float32)

            q = self._proj_text(t_tensor)
            k = self._proj_image(i_tensor)
            v = self._proj_image(i_tensor)

            attn_output, attn_weights = self._torch_layer(q, k, v)
            fused = self._layer_norm(attn_output + q)

            return {
                "algorithm_id": "A01",
                "method": "PyTorch Multihead Cross-Attention",
                "fused_shape": list(fused.shape),
                "fused_embedding": fused.squeeze(0).tolist(),
                "attention_weights": attn_weights.squeeze(0).tolist(),
                "clinical_weights_loaded": False,
                "disclaimer": "Uncalibrated architectural inference only; not a validated diagnostic fusion.",
            }

        # Deterministic standard attention fallback: Softmax(Q K^T / sqrt(d_k)) V
        return self._pure_numerical_attention(text_features, image_features)

    def _pure_numerical_attention(
        self,
        q_vecs: List[List[float]],
        kv_vecs: List[List[float]],
    ) -> Dict[str, Any]:
        """Pure-Python standard dot-product attention for testing without PyTorch."""
        seq_q = len(q_vecs)
        seq_kv = len(kv_vecs)
        dim = len(q_vecs[0]) if seq_q > 0 else self.embed_dim
        scale = 1.0 / math.sqrt(max(1, dim))

        attn_weights: List[List[float]] = []
        for i in range(seq_q):
            scores = []
            for j in range(seq_kv):
                dot = sum(q_vecs[i][k] * kv_vecs[j][k] for k in range(min(dim, len(kv_vecs[j]))))
                scores.append(dot * scale)

            # Softmax
            max_s = max(scores) if scores else 0.0
            exp_scores = [math.exp(s - max_s) for s in scores]
            sum_exp = sum(exp_scores) or 1.0
            probs = [e / sum_exp for e in exp_scores]
            attn_weights.append(probs)

        # Weighted value sum + residual addition
        fused: List[List[float]] = []
        for i in range(seq_q):
            out_vec = [0.0] * dim
            for j in range(seq_kv):
                w = attn_weights[i][j]
                for k in range(dim):
                    out_vec[k] += w * kv_vecs[j][k]
            # Residual add
            res = [round(out_vec[k] + q_vecs[i][k], 5) for k in range(dim)]
            fused.append(res)

        return {
            "algorithm_id": "A01",
            "method": "Standard Scaled Dot-Product Cross-Attention (Deterministic)",
            "fused_shape": [1, seq_q, dim],
            "fused_embedding": fused,
            "attention_weights": attn_weights,
            "clinical_weights_loaded": False,
            "disclaimer": "Architectural simulation only; clinical multimodal fusion requires trained calibrated weights.",
        }
