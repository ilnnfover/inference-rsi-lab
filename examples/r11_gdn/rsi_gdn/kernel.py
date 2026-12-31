# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""C4.1 four-row variant for contiguous value heads, no mapped tokens."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_tokens"])
def rsi_gdn_four_rows_kernel(
    packed,
    a,
    b,
    a_log,
    dt_bias,
    q,
    k,
    v,
    g,
    beta,
    num_tokens,
    packed_stride,
    a_stride,
    b_stride,
):
    # One program owns four consecutive tokens. Keep the reduction within each head.
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    valid = rows < num_tokens
    cols = tl.arange(0, 8)[:, None] * 128 + tl.arange(0, 128)[None, :]
    src = rows[:, None, None] * packed_stride + cols[None, :, :]
    dst = rows[:, None, None] * 1024 + cols[None, :, :]
    for part in tl.static_range(2):
        x = tl.load(packed + src + part * 1024, valid[:, None, None], other=0).to(tl.float32)
        norm = x * tl.rsqrt(tl.sum(x * x, 2) + 1.0e-6)[:, :, None]
        if part == 0:
            tl.store(q + dst, norm, valid[:, None, None])
        else:
            tl.store(k + dst, norm, valid[:, None, None])

    col = tl.arange(0, 2048)[None, :]
    token = rows[:, None]
    mask = valid[:, None]
    values = tl.load(packed + token * packed_stride + 2048 + col, mask, other=0)
    tl.store(v + token * 2048 + col, values, mask)

    head = tl.arange(0, 16)[None, :]
    x = tl.load(a + token * a_stride + head, mask, other=0).to(tl.float32)
    x += tl.load(dt_bias + head).to(tl.float32)
    decay = -tl.exp(tl.load(a_log + head).to(tl.float32))
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    gate = tl.load(b + token * b_stride + head, mask, other=0).to(tl.float32)
    tl.store(g + token * 16 + head, decay * softplus, mask)
    tl.store(beta + token * 16 + head, tl.sigmoid(gate), mask)
