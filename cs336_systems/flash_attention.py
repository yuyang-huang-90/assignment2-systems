"""FlashAttention-2 in plain PyTorch: a slow, readable reference for the Triton kernel.

Shapes (test values in brackets):
    Q: (batch, n_queries, d)    [4, 128, 64]
    K: (batch, n_keys, d)       [4, 128, 64]
    V: (batch, n_keys, d)       [4, 128, 64]
    O: (batch, n_queries, d)    output
    L: (batch, n_queries)       log-sum-exp of each row of scores
"""

import math

import torch

Q_TILE = 16
K_TILE = 16


class FlashAttentionPyTorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        # is_causal is ignored until the Triton step.
        batch, n_queries, d = Q.shape
        n_keys = K.shape[1]
        scale = 1 / math.sqrt(d)

        # THE IDEA: each query takes a weighted average of the values.
        # We see the keys a few at a time, so we keep, for every query:
        #     o = running top      (weights * values, added up)
        #     l = running bottom   (weights, added up)
        #     m = biggest score seen so far
        # and divide o / l only at the end.

        O = torch.empty_like(Q)
        L = torch.empty((batch, n_queries), device=Q.device)

        for i in range(0, n_queries, Q_TILE):
            q = Q[:, i:i+Q_TILE,:]
            o = torch.zeros_like(q)
            l = torch.zeros((batch, Q_TILE), device=Q.device)
            m = torch.full((batch, Q_TILE), -math.inf ,device=Q.device)

            for j in range(0, n_keys, K_TILE):
                k = K[:,j:j+K_TILE,:]
                v = V[:,j:j+K_TILE,:]
                s = q @ k.transpose(-2, -1) * scale
                raw_max = s.max(-1).values
                m_new = torch.max(m, raw_max)
                p = torch.exp(s - m_new[..., None])
                shrink = torch.exp(m - m_new)
                l = shrink * l + p.sum(dim=-1)
                o = shrink[..., None] * o + p @ v
                m = m_new
            O[:, i:i+Q_TILE,:] = o / l[..., None]
            L[:, i:i+Q_TILE] = m + torch.log(l)

        ctx.save_for_backward(Q, K, V, O, L)
        return O

    @staticmethod
    def backward(ctx, dO):
        # THE IDEA: dO says how the loss wants each output to change.
        # Walk the forward steps in reverse to find dQ, dK, dV.
        #     dO, dQ: shaped like Q      dK: like K      dV: like V

        Q, K, V, O, L = ctx.saved_tensors
        # Do the math in float32 (L already is), then return the input dtype.
        dtype = Q.dtype
        Q, K, V, O, dO = (t.float() for t in (Q, K, V, O, dO))

        scale = 1 / math.sqrt(Q.shape[-1])
        S = Q @ K.transpose(-2, -1) * scale
        if getattr(ctx, "is_causal", False):
            # Same mask as the forward pass, so hidden keys get weight 0.
            visible = torch.ones(S.shape[-2:], dtype=torch.bool, device=S.device).tril()
            S = torch.where(visible, S, -1e6)
        P = torch.exp(S - L[...,None])

        dV = P.transpose(-2, -1) @ dO

        dP = dO @ V.transpose(-2, -1)

        D = torch.sum(O * dO, dim=-1)
        dS = P * (dP - D[...,None])

        dQ = dS @ K * scale
        dK = dS.transpose(-2, -1) @ Q * scale

        return dQ.to(dtype), dK.to(dtype), dV.to(dtype), None
