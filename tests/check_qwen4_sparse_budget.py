"""Exercise the Qwen4 indexer's true 512-block boundary and hidden-state gradients."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.qwen4_sequence import PackedQSA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    args = parser.parse_args()
    with BasaltExperts.open(args.pack) as pack:
        mixer = PackedQSA(pack, 3, "cuda")
    torch.manual_seed(117)
    length = 4*514 + 1
    x = torch.randn(length, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    masks = []
    def capture(_module, _inputs, output):
        final = output[0,0,-1].detach()
        masks.append(final.clone() if final.dtype == torch.bool else (final == 0))
    handle = mixer.attn.indexer.register_forward_hook(capture)
    try:
        out = mixer(x, [length])
    finally:
        handle.remove()
    selected, = masks
    groups = selected[:-1].view(-1,4)
    assert selected[-1] and groups.all(1).sum().item() == 512
    assert torch.equal(groups.all(1), groups.any(1))
    dx, = torch.autograd.grad(out[-1].float().square().sum(), x)
    assert dx.isfinite().all() and dx[~selected].count_nonzero() == 0
    assert dx[selected].abs().amax(1).gt(0).all()
    print("512 whole blocks and 1 live tail token selected; 8 excluded tokens have zero gradient",
          torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    main()
