"""Compare five outputs with the frozen host in a fresh process, never start a service."""

import argparse
import os
import sys
import types
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    args = parser.parse_args()
    cpu = args.device == "cpu"
    if cpu:
        os.environ.update(TRITON_INTERPRET="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
        import triton
        from triton import language as tl

        # The two kernels import just these symbols. Avoid starting vLLM for CPU replay.
        shim = types.ModuleType("vllm.triton_utils")
        shim.tl, shim.triton = tl, triton
        sys.modules["vllm.triton_utils"] = shim
    elif os.getenv("TRITON_INTERPRET") == "1":
        parser.error("unset TRITON_INTERPRET for device validation")

    import rsi_gdn
    import torch
    from betterscale.models.qwen35 import preprocess as host
    from rsi_gdn import kernel

    original = host.preprocess
    os.environ["VLLM_HUST_RSI_GDN"] = "1"
    rsi_gdn.register()
    rsi_gdn.register()
    if host.preprocess is original:
        raise RuntimeError("candidate disabled")
    torch.manual_seed(123)
    for n in (3, 15, 16, 17, 24, 64, 65):
        x, a, b, log, bias = [
            torch.randn(shape, dtype=torch.bfloat16, device=args.device)
            for shape in [(n, 4096), (n, 32), (n, 32), (16,), (16,)]
        ]
        values = x, a[:, 16:], b[:, :16], log, bias
        ref = original(*values)
        if cpu and 16 <= n <= 64:
            out = [torch.empty_like(t) for t in ref]
            kernel.rsi_gdn_four_rows_kernel[((n + 3) // 4,)](
                *values, *out, n, 4096, 32, 32, num_warps=4
            )
            branch = "interpreted kernel"
        else:
            real = kernel.rsi_gdn_four_rows_kernel
            with patch.object(kernel, "rsi_gdn_four_rows_kernel") as probe:
                probe.__getitem__.side_effect = real.__getitem__
                out = host.preprocess(*values)
                calls = probe.__getitem__.call_count
            if calls != int(16 <= n <= 64):
                raise RuntimeError(f"unexpected launches {n=} {calls=}")
            branch = "candidate" if calls else "fallback"
        for actual, expected in zip(out, ref, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print(args.device, n, branch, "PASS")
        if n == 24:
            mapping = torch.arange(15, -1, -1, device=args.device, dtype=torch.int32)
            for indices, major in ((mapping, False), (None, True), (mapping, True)):
                ref = original(*values, token_map=indices, q_head_major=major)
                with patch.object(kernel, "rsi_gdn_four_rows_kernel") as probe:
                    out = host.preprocess(*values, token_map=indices, q_head_major=major)
                    probe.__getitem__.assert_not_called()
                for actual, expected in zip(out, ref, strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)
                print(
                    args.device, "mapped", indices is not None, "head-major", major, "fallback PASS"
                )


if __name__ == "__main__":
    main()
