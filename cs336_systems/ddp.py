"""Data parallel training: same weights on every rank, averaged gradients."""

import torch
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


class FlatDDP(NaiveDDP):
    """Like NaiveDDP, but one all_reduce for all gradients together."""

    def finish_gradient_synchronization(self):
        grads = [p.grad for p in self.module.parameters() if p.grad is not None]

        flat = torch.cat([g.flatten() for g in grads])

        dist.all_reduce(flat)
        flat /= dist.get_world_size()

        # Copy each piece of flat back into its gradient.
        start = 0
        for g in grads:
            n = g.numel()
            piece = flat[start : start + n]
            g.copy_(piece.view_as(g))
            start = start + n
