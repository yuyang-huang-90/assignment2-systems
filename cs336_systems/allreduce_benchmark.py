"""How long does all_reduce take for different tensor sizes?"""

import argparse
import statistics
import timeit

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, args):
    """Runs once in every process."""
    device = "cpu"
    if args.device == "cuda":
        device = f"cuda:{rank % torch.cuda.device_count()}"
        torch.cuda.set_device(device)

    dist.init_process_group(args.backend, init_method="tcp://localhost:12391", rank=rank, world_size=args.nprocs)
    print(f"rank {dist.get_rank()} of {dist.get_world_size()}: connected, using {device}", flush=True)

    for size_mb in args.sizes_mb:
        n = size_mb * 1_000_000 // 4  # float32 = 4 bytes
        data = torch.ones(n, dtype=torch.float32, device=device)

        for _ in range(args.warmup):
            dist.all_reduce(data)

        if args.device == "cuda":
            torch.cuda.synchronize()  # finish the warm-up before timing

        times = []
        for _ in range(args.steps):
            before = timeit.default_timer()
            dist.all_reduce(data)
            if args.device == "cuda":
                torch.cuda.synchronize()
            times.append(timeit.default_timer() - before)

        if rank == 0:
            mean_ms = statistics.mean(times) * 1000
            print(f"{args.nprocs} procs  {size_mb:5d} MB  {mean_ms:9.2f} ms", flush=True)

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--nprocs", type=int, default=2)
    parser.add_argument("--sizes-mb", type=int, nargs="+", default=[1, 10, 100, 1000])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    mp.spawn(worker, args=(args,), nprocs=args.nprocs)


if __name__ == "__main__":
    main()
