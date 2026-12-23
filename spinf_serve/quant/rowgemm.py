"""A bf16 GEMM with fp32 accumulation and one fixed tile configuration (never tuned by shape): for the small linears of the Qwen4
fast path (hyper-connection down / inject, the router, the GDN's b / a rows, the indexer, PLE projections) where cuBLAS would pick
its kernel by M and with it a row's rounding (docs/BATCH_INVARIANCE.md, QWEN.md §5). Each output element is the sum over K of
bf16 products accumulated in fp32 in BK-sized steps in ascending K order, the same for every row whatever M is: batch-invariant
without the fixed row chunks of the slow path (model.fixed_rows_linear). M and N tails are masked."""

import torch
import triton
import triton.language as tl

TILE = {"BM": 64, "BN": 64, "BK": 64, "warps": 4, "stages": 3}


@triton.jit
def _gemm(x, w, y, M, N, K, sxm, swn, sym, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # y [M, N] = x [M, K] @ w [N, K]^T, bf16 in, fp32 accumulation, bf16 out
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    on = pid_n * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    mm = om < M
    mn = on < N
    px = x + om[:, None].to(tl.int64) * sxm + ok[None, :]
    pw = w + on[None, :].to(tl.int64) * swn + ok[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        acc = tl.dot(tl.load(px, mask=mm[:, None], other=0.0), tl.load(pw, mask=mn[None, :], other=0.0), acc)
        px += BK
        pw += BK
    tl.store(y + om[:, None].to(tl.int64) * sym + on[None, :], acc.to(tl.bfloat16), mask=mm[:, None] & mn[None, :])


def linear(x, w):
    """x [M, K] bf16, w [N, K] bf16 (K a multiple of 64) -> [M, N] bf16"""
    M, K = x.shape
    N = w.shape[0]
    assert K % TILE["BK"] == 0 and x.stride(1) == 1 and w.stride(1) == 1 and w.shape[1] == K
    y = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(M, TILE["BM"]), triton.cdiv(N, TILE["BN"]))
    _gemm[grid](
        x, w, y, M, N, K, x.stride(0), w.stride(0), y.stride(0),
        BM=TILE["BM"], BN=TILE["BN"], BK=TILE["BK"], num_warps=TILE["warps"], num_stages=TILE["stages"],
    )  # fmt: skip
    return y
