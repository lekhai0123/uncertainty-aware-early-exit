import torch
from fvcore.nn import FlopCountAnalysis


def compute_exit_flops(model):

    model.eval()

    dummy = torch.randn(1,1,28,28)

    flops = FlopCountAnalysis(model, dummy)

    total = flops.total()

    # layer names
    by_module = flops.by_module()

    fc1_flops = by_module["fc1"]
    fc2_flops = by_module["fc2"]

    exit1 = fc1_flops
    exit2 = fc1_flops + fc2_flops

    return exit1, exit2