"""Every rank keeps the full model, but only its own part of the optimizer state."""

import torch
import torch.distributed as dist


class ShardedOptimizer(torch.optim.Optimizer):
    """Weight number i is owned by rank i % world_size."""

    def __init__(self, params, optimizer_cls, **kwargs):
        super().__init__(params, kwargs)  # puts all weights into self.param_groups
        self.all_params = [p for group in self.param_groups for p in group["params"]]

        # Keep only the weights that this rank owns.
        my_params = []
        self.rank = dist.get_rank()
        for i, p in enumerate(self.all_params):
            if i % dist.get_world_size() == self.rank:
                my_params.append(p)

        # The real optimizer. It only knows my weights, so it only stores their state.
        self.local_optimizer = optimizer_cls(my_params, **kwargs)

    def step(self, closure=None):
        self.local_optimizer.step()

        # Every rank joins every broadcast: the owner sends, the others receive.
        for i, p in enumerate(self.all_params):
            dist.broadcast(p.data, src=i % dist.get_world_size())
