"""How much of a DDP training step is communication?"""

import argparse
import statistics
import timeit

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_systems.benchmark import SIZES, VOCAB_SIZE
from cs336_systems.ddp import FlatDDP, NaiveDDP, OverlappedDDP

VERSIONS = {"naive": NaiveDDP, "flat": FlatDDP, "overlapped": OverlappedDDP}


def now():
    """Read the clock after the GPU has finished its work."""
    torch.cuda.synchronize()
    return timeit.default_timer()


def train_step(model, optimizer, x, y):
    """One training step. Returns (seconds for the step, seconds communicating)."""
    step_start = now()
    optimizer.zero_grad()
    loss = cross_entropy(model(x), y)
    loss.backward()

    comm_start = now()
    model.finish_gradient_synchronization()
    comm_time = now() - comm_start

    optimizer.step()
    return now() - step_start, comm_time


def worker(rank, args):
    device = f"cuda:{rank % torch.cuda.device_count()}"
    torch.cuda.set_device(device)
    dist.init_process_group(args.backend, init_method="tcp://localhost:12392", rank=rank, world_size=args.nprocs)

    torch.manual_seed(rank)  # every rank gets its own data
    shape = (args.batch_size, args.context_length)
    x = torch.randint(VOCAB_SIZE, shape, device=device)
    y = torch.randint(VOCAB_SIZE, shape, device=device)

    model = BasicsTransformerLM(vocab_size=VOCAB_SIZE, context_length=args.context_length, **SIZES[args.size]).to(device)
    model = VERSIONS[args.version](model)
    optimizer = AdamW(model.parameters())

    for _ in range(args.warmup):
        train_step(model, optimizer, x, y)

    step_times, comm_times = [], []
    for _ in range(args.steps):
        step_time, comm_time = train_step(model, optimizer, x, y)
        step_times.append(step_time)
        comm_times.append(comm_time)

    if rank == 0:
        step_ms = statistics.mean(step_times) * 1000
        comm_ms = statistics.mean(comm_times) * 1000
        print(f"step {step_ms:.0f} ms, communication {comm_ms:.0f} ms ({comm_ms / step_ms:.0%})", flush=True)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=VERSIONS, default="naive")
    parser.add_argument("--size", choices=SIZES, default="small")
    parser.add_argument("--batch-size", type=int, default=4, help="per rank")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--nprocs", type=int, default=2)
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    mp.spawn(worker, args=(args,), nprocs=args.nprocs)


if __name__ == "__main__":
    main()
