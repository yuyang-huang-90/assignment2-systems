"""FlashAttention-2 forward as a Triton kernel (backward reuses the PyTorch one).

The kernel is the code for ONE worker: one batch item and one tile of queries.
Your PyTorch `for i` loop is gone (the workers replace it); the `for j` loop stays.
"""

import math

import torch
import triton
import triton.language as tl

from cs336_systems.flash_attention import FlashAttentionPyTorch

Q_TILE = 16
K_TILE = 16


@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    # Who am I?
    query_tile = tl.program_id(0)
    batch = tl.program_id(1)

    # A "window" onto my rows of Q (given, as an example to copy).
    Q_win = tl.make_block_ptr(
        Q_ptr + batch * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    K_win = tl.make_block_ptr(
        K_ptr + batch * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    V_win = tl.make_block_ptr(
        V_ptr + batch * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    O_win = tl.make_block_ptr(
        O_ptr + batch * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    L_win = tl.make_block_ptr(
        L_ptr + batch * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    # The last tile may reach past the data: boundary_check guards every load/store.
    q = tl.load(Q_win, boundary_check=(0, 1), padding_option="zero")
    o = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m = tl.full((Q_TILE_SIZE,), -float("inf"), dtype=tl.float32)

    for j in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        k = tl.load(K_win, boundary_check=(0, 1), padding_option="zero")
        v = tl.load(V_win, boundary_check=(0, 1), padding_option="zero")

        # Scores of my queries against this tile of keys.
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale  # (Q_TILE, K_TILE)

        # Padding past the last key must get no weight.
        k_pos = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
        s = tl.where(k_pos[None, :] < N_KEYS, s, -1e6)

        if is_causal:
            # A query may only see keys at its own position or earlier.
            q_pos = query_tile * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            s = tl.where(q_pos[:, None] >= k_pos[None, :], s, -1e6)

        # Online softmax, as in the PyTorch version.
        m_new = tl.maximum(m, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        shrink = tl.exp(m - m_new)
        l = shrink * l + tl.sum(p, axis=1)
        o = shrink[:, None] * o + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        m = m_new

        K_win = K_win.advance((K_TILE_SIZE, 0))
        V_win = V_win.advance((K_TILE_SIZE, 0))

    tl.store(O_win, (o / l[:, None]).to(O_ptr.dtype.element_ty), boundary_check=(0, 1))
    tl.store(L_win, m + tl.log(l), boundary_check=(0,))


class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        batch, n_queries, d = Q.shape
        n_keys = K.shape[1]

        O = torch.empty_like(Q)
        L = torch.empty((batch, n_queries), dtype=torch.float32, device=Q.device)

        # One worker per (query tile, batch item).
        grid = (triton.cdiv(n_queries, Q_TILE), batch)
        flash_fwd_kernel[grid](
            Q, K, V,
            O, L,
            *Q.stride(),
            *K.stride(),
            *V.stride(),
            *O.stride(),
            *L.stride(),
            n_queries, n_keys,
            scale=1 / math.sqrt(d),
            D=d,
            Q_TILE_SIZE=Q_TILE,
            K_TILE_SIZE=K_TILE,
            is_causal=is_causal,
        )

        ctx.save_for_backward(Q, K, V, O, L)
        ctx.is_causal = is_causal
        return O

    # Same math as the PyTorch backward.
    backward = staticmethod(FlashAttentionPyTorch.backward)
