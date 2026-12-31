"""Compare plain attention with FlashAttention (Triton forward): time and peak memory."""

import argparse
import math
import statistics
import timeit

import torch

from cs336_systems.flash_attention_triton import FlashAttentionTriton


def plain_attention(Q, K, V, is_causal=True):
    S = Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1])
    if is_causal:
        visible = torch.ones(S.shape[-2:], dtype=torch.bool, device=S.device).tril()
        S = torch.where(visible, S, -1e6)
    return torch.softmax(S, dim=-1) @ V


VERSIONS = {"plain": plain_attention, "flash": FlashAttentionTriton.apply}


def timed(fn):
    """Run fn once; return its result and the time in ms, including the GPU work."""
    torch.cuda.synchronize()
    start = timeit.default_timer()
    out = fn()
    torch.cuda.synchronize()
    return out, (timeit.default_timer() - start) * 1000


def measure(attention, length, args):
    Q, K, V = (torch.randn(args.batch_size, length, args.d, device="cuda", requires_grad=True) for _ in range(3))
    dO = torch.randn_like(Q)
    base = torch.cuda.memory_allocated()  # the inputs, not counted below
    forward, backward = [], []
    fwd_peak = total_peak = 0
    for step in range(args.warmup + args.steps):
        Q.grad = K.grad = V.grad = None
        torch.cuda.reset_peak_memory_stats()
        out, t_forward = timed(lambda: attention(Q, K, V, True))
        fwd_peak = torch.cuda.max_memory_allocated() - base
        _, t_backward = timed(lambda: out.backward(dO))
        total_peak = torch.cuda.max_memory_allocated() - base
        out = None  # free the output before the next step
        if step >= args.warmup:
            forward.append(t_forward)
            backward.append(t_backward)
    mib = 1024**2
    return statistics.median(forward), statistics.median(backward), fwd_peak / mib, total_peak / mib


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 4096, 8192, 16384])
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    args = p.parse_args()

    print("length  version  fwd ms  bwd ms  fwd MiB  fwd+bwd MiB")
    for length in args.lengths:
        for name, attention in VERSIONS.items():
            try:
                fwd, bwd, fwd_mem, total_mem = measure(attention, length, args)
                print(f"{length:6d}  {name:7s}  {fwd:6.2f}  {bwd:6.2f}  {fwd_mem:7.0f}  {total_mem:11.0f}")
            except torch.cuda.OutOfMemoryError:
                print(f"{length:6d}  {name:7s}  out of memory")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
