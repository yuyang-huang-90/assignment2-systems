"""Time forward, backward and optimizer step of the basics Transformer."""

import argparse
import statistics
import timeit
from functools import partial
from pathlib import Path

import torch
import torch.cuda.nvtx as nvtx
from torch.utils.checkpoint import checkpoint

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW

VOCAB_SIZE = 10_000

SIZES = {
    "small": dict(d_model=768, d_ff=3072, num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096, num_layers=24, num_heads=16),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=SIZES, default="small")
    p.add_argument("--mode", choices=["forward", "backward", "step"], default="forward")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--context-length", type=int, default=512)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--memory", action="store_true")
    p.add_argument("--checkpoint", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    model = BasicsTransformerLM(
        vocab_size=VOCAB_SIZE, context_length=args.context_length, **SIZES[args.size]
    ).cuda()
    if args.checkpoint:
        for block in model.layers:
            block.forward = partial(checkpoint, block.forward, use_reentrant=False)
    x = torch.randint(
        high=VOCAB_SIZE, size=(args.batch_size, args.context_length), device="cuda"
    )
    y = torch.randint(
        high=VOCAB_SIZE, size=(args.batch_size, args.context_length), device="cuda"
    )
    optimizer = AdamW(params=model.parameters())

    def run_one_step() -> None:
        with nvtx.range("forward"):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                logits = model(x)
                if args.mode in ("backward", "step"):
                    loss = cross_entropy(logits, y)
            torch.cuda.synchronize()
        if args.mode in ("backward", "step"):
            with nvtx.range("backward"):
                loss.backward()
                torch.cuda.synchronize()
        if args.mode == "step":
            with nvtx.range("optimizer"):
                optimizer.step()
                torch.cuda.synchronize()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

    for _ in range(args.warmup):
        run_one_step()
    torch.cuda.reset_peak_memory_stats()
    result = []
    for _ in range(args.steps):
        before = timeit.default_timer()
        run_one_step()
        result.append(timeit.default_timer() - before)
    print(result)
    print(f"mean: {statistics.mean(result)} std: {statistics.stdev(result)}")
    print(f"peak memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
    if args.memory:
        path = Path("../profiles") / f"{args.size}_{args.mode}{'_bf16' if args.bf16 else ''}{'_ckpt' if args.checkpoint else ''}.pickle"
        path.parent.mkdir(exist_ok=True)
        torch.cuda.memory._record_memory_history(max_entries=1_000_000)
        run_one_step()
        torch.cuda.memory._dump_snapshot(str(path))
        torch.cuda.memory._record_memory_history(enabled=None)
        print(f"memory snapshot: {path}")


if __name__ == "__main__":
    main()
