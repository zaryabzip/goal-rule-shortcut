"""Optional attention for the fast engine: grouped-query SDPA without repeat_kv ("grs_sdpa_gqa").

transformers' sdpa attention repeats K/V to the query heads whenever a mask is passed (repeat_kv; its use_gqa_in_sdpa
needs a mask of None), so every masked decode step copies O(context) x n_rep per layer. This implementation never calls
repeat_kv:
- one query token per row (decode): the query heads of each K/V group are folded into the query axis, [B, kv_heads,
  groups, dim], and SDPA runs on the K/V as they are, with the mask broadcast over the group (exact GQA on every
  backend, no K/V copy);
- otherwise: SDPA with enable_gqa=True (torch >= 2.5).
It is registered through transformers' AttentionInterface (and AttentionMaskInterface, with sdpa's mask) and selected
per forward by the fast engine's setup(attention="grs_sdpa_gqa"); off by default. bench.py measures both settings.
"""

import torch.nn.functional as F

NAME = "grs_sdpa_gqa"


def grs_sdpa_gqa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """query [B, Hq, q, d], key / value [B, Hkv, kv, d] -> (output [B, q, Hq, d], None), as sdpa_attention_forward."""
    if attention_mask is not None and attention_mask.ndim == 4:
        attention_mask = attention_mask[:, :, :, :key.shape[-2]]
    B, Hq, q, d = query.shape
    Hkv = key.shape[1]
    if is_causal is None:
        is_causal = q > 1 and attention_mask is None and getattr(module, "is_causal", True)
    if Hq != Hkv and q == 1:
        groups = Hq // Hkv                              # query head h reads K/V head h // groups (as repeat_kv)
        out = F.scaled_dot_product_attention(query.reshape(B, Hkv, groups, d), key, value, attn_mask=attention_mask,
                                             dropout_p=dropout, scale=scaling)
        out = out.reshape(B, Hq, 1, out.shape[-1])
    else:
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask, dropout_p=dropout,
                                             scale=scaling, is_causal=is_causal, enable_gqa=Hq != Hkv)
    return out.transpose(1, 2).contiguous(), None


def register():
    """Register NAME with AttentionInterface and AttentionMaskInterface; False when this transformers lacks them."""
    try:
        from transformers import AttentionInterface, AttentionMaskInterface
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    except ImportError:
        return False
    AttentionInterface.register(NAME, grs_sdpa_gqa)
    AttentionMaskInterface.register(NAME, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    return True
