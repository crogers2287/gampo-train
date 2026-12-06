"""K4 device/stream isolation when an external caller switches the current GPU."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels._ext import ops
from strata_kernels.routing import qwen4_route_and_pack


def main():
    assert torch.cuda.device_count() == 2
    torch.manual_seed(42)
    for device in (0, 1):
        assert torch.cuda.get_device_capability(device) == (12, 0)
        x = torch.randn(7, 2048, device=device, dtype=torch.bfloat16)
        w = torch.randn(129, 2048, device=device, dtype=torch.bfloat16)
        out = torch.empty(7, 129, device=device)
        ref = (x.double() @ w.double().T).float()
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream), torch.cuda.device(1 - device):
            logits = torch.zeros(7, 256, device=device, requires_grad=True)
            ids, scores, *_ = qwen4_route_and_pack(logits)
            scores[:, 0].sum().backward()
            for _ in range(2):
                ops().bf16_gemm_det(x, w, out, True, False)
                assert torch.cuda.current_device() == 1 - device
        stream.synchronize()
        assert ids[0].tolist() == list(range(8))
        assert torch.isfinite(logits.grad).all() and logits.grad[:, 8:].count_nonzero() == 0
        torch.testing.assert_close(out, ref, atol=5e-4, rtol=5e-5)
        print(torch.cuda.get_device_name(device), torch.cuda.max_memory_allocated(device),
              torch.cuda.max_memory_reserved(device))


if __name__ == "__main__":
    main()
