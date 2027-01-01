"""FSDP: every rank stores only a slice of each weight, and borrows the rest to compute."""

import torch
import torch.distributed as dist
import torch.nn as nn

from cs336_basics.model import Embedding, Linear


class FSDP(nn.Module):
    """Life of one layer:

    forward:    gather -> compute -> free
    backward:   gather -> compute -> reduce_gradient (which also frees)
    """

    def __init__(self, module, compute_dtype=None):
        super().__init__()
        self.module = module
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        # Same start, as in DDP.
        for p in module.parameters():
            dist.broadcast(p.data, src=0)

        # Only the big layers are sliced. The small norms stay whole on every rank.
        self.layers = [m for m in module.modules() if isinstance(m, Linear | Embedding)]
        for layer in self.layers:
            self.keep_my_slice(layer, compute_dtype)
            layer.register_forward_pre_hook(lambda layer, x: self.gather(layer))
            layer.register_forward_hook(lambda layer, x, y: self.free(layer))
            layer.register_full_backward_pre_hook(lambda layer, grad: self.gather(layer))
            layer.weight.register_post_accumulate_grad_hook(lambda p, layer=layer: self.reduce_gradient(layer))

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def keep_my_slice(self, layer, compute_dtype):
        """Runs once: cut the weight into rows, keep only mine."""
        weight = layer.weight.data
        assert weight.shape[0] % self.world_size == 0, "the rows must divide evenly"

        # Room for the borrowed full weight. Empty (0 bytes) while nobody uses it.
        layer.full = torch.empty_like(weight, dtype=compute_dtype)
        layer.full_bytes = layer.full.untyped_storage().nbytes()
        layer.full.untyped_storage().resize_(0)

        # Cut out this rank's rows.
        chunk_size = weight.shape[0] // self.world_size
        my_slice = weight[self.rank * chunk_size : (self.rank + 1) * chunk_size]
        layer.weight.data = my_slice.clone()  # clone: a real copy, so the full weight can go

    def gather(self, layer):
        """Before computing: borrow the full weight."""
        layer.my_slice = layer.weight.data
        layer.full.untyped_storage().resize_(layer.full_bytes)  # make room

        # Everyone gives their slice, everyone gets the full weight.
        dist.all_gather_into_tensor(layer.full, layer.my_slice.to(layer.full.dtype))

        layer.weight.data = layer.full

    def free(self, layer):
        """After computing: give the full weight back, keep my slice."""
        layer.weight.data = layer.my_slice
        layer.full.untyped_storage().resize_(0)

    def reduce_gradient(self, layer):
        """The full gradient is ready: average it over the ranks, keep my rows."""
        full_grad = layer.weight.grad
        layer.weight.grad = None
        self.free(layer)

        my_grad = torch.empty_like(layer.my_slice, dtype=full_grad.dtype)
        # Sum the full gradients, each rank gets its own rows of the sum.
        dist.reduce_scatter_tensor(my_grad, full_grad)

        # Sum -> average, stored where the optimizer looks for it.
        layer.weight.grad = my_grad.to(layer.my_slice.dtype) / self.world_size

    def finish_gradient_synchronization(self):
        """Call after loss.backward() and before optimizer.step()."""
        sliced = {layer.weight for layer in self.layers}
        for p in self.module.parameters():
            if p not in sliced and p.grad is not None:  # a norm, whole on every rank
                dist.all_reduce(p.grad)
                p.grad /= self.world_size

    def gather_full_params(self):
        """Every weight in full size, for checking and saving."""
        params = {name: p.data for name, p in self.module.named_parameters()}
        for name, layer in self.module.named_modules():
            if layer in self.layers:
                full = torch.empty(layer.full.shape, device=layer.weight.device)
                dist.all_gather_into_tensor(full, layer.weight.data)
                params[f"{name}.weight"] = full
        return params
