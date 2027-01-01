"""Memory and step time of DDP, DDP with a sharded optimizer, and FSDP."""

import argparse
import statistics

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_systems.benchmark import SIZES, VOCAB_SIZE
from cs336_systems.ddp import OverlappedDDP
from cs336_systems.ddp_benchmark import now
from cs336_systems.fsdp import FSDP
from cs336_systems.sharded_optimizer import ShardedOptimizer


def allocated_mb():
    """Memory held by this process's tensors right now."""
    return torch.cuda.memory_allocated() / 1e6


def worker(rank, args):
    device = f"cuda:{rank % torch.cuda.device_count()}"
    torch.cuda.set_device(device)
    dist.init_process_group(args.backend, init_method="tcp://localhost:12393", rank=rank, world_size=args.nprocs)

    torch.manual_seed(rank)  # every rank gets its own data
    shape = (args.batch_size, args.context_length)
    x = torch.randint(VOCAB_SIZE, shape, device=device)
    y = torch.randint(VOCAB_SIZE, shape, device=device)

    model = BasicsTransformerLM(vocab_size=VOCAB_SIZE, context_length=args.context_length, **SIZES[args.size])
    model = FSDP(model.to(device)) if args.method == "fsdp" else OverlappedDDP(model.to(device))
    optimizer = ShardedOptimizer(model.parameters(), AdamW) if args.method == "sharded" else AdamW(model.parameters())
    memory = {"weights": allocated_mb()}

    times = []
    for step in range(args.warmup + args.steps):
        start = now()
        optimizer.zero_grad()
        cross_entropy(model(x), y).backward()
        model.finish_gradient_synchronization()
        if step == 0:
            memory["+ gradients"] = allocated_mb()
        optimizer.step()
        if step == 0:
            memory["+ optimizer state"] = allocated_mb()
            torch.cuda.reset_peak_memory_stats()
        if step >= args.warmup:
            times.append(now() - start)
    memory["peak in a step"] = torch.cuda.max_memory_allocated() / 1e6

    all_memory = [None] * args.nprocs
    dist.all_gather_object(all_memory, memory)  # one dict per rank
    if rank == 0:
        print(args.method)
        for name in memory:
            print(f"  {name:18s}", *(f"rank {r}: {m[name]:5.0f} MB  " for r, m in enumerate(all_memory)))
        print(f"  step time          {statistics.mean(times) * 1000:.0f} ms", flush=True)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["ddp", "sharded", "fsdp"], default="ddp")
    parser.add_argument("--size", choices=SIZES, default="small")
    parser.add_argument("--batch-size", type=int, default=4, help="per rank")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--nprocs", type=int, default=2)
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    mp.spawn(worker, args=(args,), nprocs=args.nprocs)


if __name__ == "__main__":
    main()
