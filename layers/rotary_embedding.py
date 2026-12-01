from functools import lru_cache
import torch
from torch import nn
import triton
import triton.language as tl


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


@triton.jit
def _fused_qk_norm_rope_token_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    qw_ptr,
    kw_ptr,
    cos_sin_ptr,
    pos_ptr,
    q_stride_m,
    q_stride_h,
    k_stride_m,
    k_stride_h,
    q_out_stride_m,
    q_out_stride_h,
    k_out_stride_m,
    k_out_stride_h,
    eps: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
):
    tok_idx = tl.program_id(0)

    # 1. 每 Token 仅加载一次 pos 和 cos/sin，复用 24 次
    pos = tl.load(pos_ptr + tok_idx)
    cs_base = cos_sin_ptr + pos * HEAD_DIM
    half_cols = tl.arange(0, HALF_DIM)
    cos = tl.load(cs_base + half_cols).to(tl.float32)[None, :]
    sin = tl.load(cs_base + HALF_DIM + half_cols).to(tl.float32)[None, :]

    # 2. 一次性向量化处理全部 Q Heads: [NUM_Q_HEADS, HALF_DIM]
    q_heads = tl.arange(0, NUM_Q_HEADS)[:, None]
    q_in_base = q_ptr + tok_idx * q_stride_m + q_heads * q_stride_h
    q_out_base = q_out_ptr + tok_idx * q_out_stride_m + q_heads * q_out_stride_h

    qx1 = tl.load(q_in_base + half_cols[None, :]).to(tl.float32)
    qx2 = tl.load(q_in_base + HALF_DIM + half_cols[None, :]).to(tl.float32)

    q_var = tl.sum(qx1 * qx1 + qx2 * qx2, axis=1)[:, None] / HEAD_DIM
    q_inv_rms = tl.math.rsqrt(q_var + eps)

    qw1 = tl.load(qw_ptr + half_cols).to(tl.float32)[None, :]
    qw2 = tl.load(qw_ptr + HALF_DIM + half_cols).to(tl.float32)[None, :]

    qnx1 = qx1 * q_inv_rms * qw1
    qnx2 = qx2 * q_inv_rms * qw2

    qy1 = qnx1 * cos - qnx2 * sin
    qy2 = qnx2 * cos + qnx1 * sin

    tl.store(q_out_base + half_cols[None, :], qy1.to(q_out_ptr.dtype.element_ty))
    tl.store(q_out_base + HALF_DIM + half_cols[None, :], qy2.to(q_out_ptr.dtype.element_ty))

    # 3. 一次性向量化处理全部 K Heads: [NUM_K_HEADS, HALF_DIM]
    k_heads = tl.arange(0, NUM_K_HEADS)[:, None]
    k_in_base = k_ptr + tok_idx * k_stride_m + k_heads * k_stride_h
    k_out_base = k_out_ptr + tok_idx * k_out_stride_m + k_heads * k_out_stride_h

    kx1 = tl.load(k_in_base + half_cols[None, :]).to(tl.float32)
    kx2 = tl.load(k_in_base + HALF_DIM + half_cols[None, :]).to(tl.float32)

    k_var = tl.sum(kx1 * kx1 + kx2 * kx2, axis=1)[:, None] / HEAD_DIM
    k_inv_rms = tl.math.rsqrt(k_var + eps)

    kw1 = tl.load(kw_ptr + half_cols).to(tl.float32)[None, :]
    kw2 = tl.load(kw_ptr + HALF_DIM + half_cols).to(tl.float32)[None, :]

    knx1 = kx1 * k_inv_rms * kw1
    knx2 = kx2 * k_inv_rms * kw2

    ky1 = knx1 * cos - knx2 * sin
    ky2 = knx2 * cos + knx1 * sin

    tl.store(k_out_base + half_cols[None, :], ky1.to(k_out_ptr.dtype.element_ty))
    tl.store(k_out_base + HALF_DIM + half_cols[None, :], ky2.to(k_out_ptr.dtype.element_ty))


_COMPILED_QK_ROPE_CACHE = {}


def fused_qk_norm_rope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, num_q_heads, head_dim = query.shape
    num_k_heads = key.shape[1]
    half_dim = head_dim // 2

    q_out = torch.empty((num_tokens, num_q_heads, head_dim), dtype=query.dtype, device=query.device)
    k_out = torch.empty((num_tokens, num_k_heads, head_dim), dtype=key.dtype, device=key.device)

    cache_key = (query.dtype, positions.dtype, num_q_heads, num_k_heads, head_dim, eps)
    compiled_kernel = _COMPILED_QK_ROPE_CACHE.get(cache_key)
    if compiled_kernel is None:
        compiled_kernel = _fused_qk_norm_rope_token_kernel.warmup(
            query,
            key,
            q_out,
            k_out,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            query.stride(0),
            query.stride(1),
            key.stride(0),
            key.stride(1),
            q_out.stride(0),
            q_out.stride(1),
            k_out.stride(0),
            k_out.stride(1),
            eps=eps,
            NUM_Q_HEADS=num_q_heads,
            NUM_K_HEADS=num_k_heads,
            HEAD_DIM=head_dim,
            HALF_DIM=half_dim,
            num_warps=4,
            num_stages=1,
            grid=(1, 1, 1),
        )
        _COMPILED_QK_ROPE_CACHE[cache_key] = compiled_kernel

    compiled_kernel[(num_tokens, 1, 1)](
        query,
        key,
        q_out,
        k_out,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        k_out.stride(0),
        k_out.stride(1),
        eps,
        num_q_heads,
        num_k_heads,
        head_dim,
        half_dim,
    )
    return q_out, k_out


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
):
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb
