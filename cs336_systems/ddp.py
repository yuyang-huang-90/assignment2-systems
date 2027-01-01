"""Data parallel training: same weights on every rank, averaged gradients."""

import torch.distributed as dist
import torch.nn as nn


class NaiveDDP(nn.Module):
    """One all_reduce per parameter, after the whole backward pass."""

    def __init__(self, module):
        super().__init__()
        self.module = module

        # Same start: everyone takes rank 0's weights.
        for p in self.module.parameters():
            dist.broadcast(p.data, src=0)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def finish_gradient_synchronization(self):
        """Call after loss.backward() and before optimizer.step()."""
        for p in self.module.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad)
                p.grad /= dist.get_world_size()
