"""quant/i8gemm.gemm_blk: the W8A8 GEMM with per-(channel, K-block) weight scales (the Qwen4 int8 group-128 dense projections):
opt-in on a CUDA device (SPINF_QWEN4_GPU=1) against an exact torch reference of the same arithmetic, bit for bit, and across
tile configurations / row counts (batch invariance)"""

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

GPU = os.environ.get("SPINF_QWEN4_GPU") == "1" and torch.cuda.is_available()


def reference(x8, sx, w8, sb):
    """fp64 stands in for the exact int32 dots; the fp32 scale product and the ascending block sum as the kernel does them"""
    from spinf_serve.quant.i8gemm import BLK

    M, K = x8.shape
    acc = torch.zeros(M, w8.shape[0], dtype=torch.float32, device=x8.device)
    for kb in range(K // BLK):
        d = (x8[:, kb * BLK : (kb + 1) * BLK].double() @ w8[:, kb * BLK : (kb + 1) * BLK].double().t()).float()
        acc = acc + d * (sx[:, kb : kb + 1] * sb[:, kb].float()[None, :])
    return acc.to(torch.bfloat16)


@pytest.mark.skipif(not GPU, reason="opt-in: SPINF_QWEN4_GPU=1 and a CUDA device")
def test_gemm_blk_is_exact_and_invariant():
    from spinf_serve.quant import i8gemm

    dev = "cuda"
    torch.manual_seed(0)
    M, N, K = 300, 384, 1024
    x = torch.randn(M, K, device=dev).to(torch.bfloat16)
    x8, sx = i8gemm.quantize(x)
    w8 = torch.randint(-128, 128, (N, K), dtype=torch.int8, device=dev)  # the full range, -128 included (QWEN4.md §7)
    sb = (torch.rand(N, K // i8gemm.BLK, device=dev) * 0.01 + 0.001).half()
    y = i8gemm.gemm_blk(x8, sx, w8, sb)
    ref = reference(x8, sx, w8, sb)
    d = (y.float() - ref.float()).abs()
    assert d.max() <= 2 * torch.finfo(torch.bfloat16).eps * ref.float().abs().max(), d.max()  # an fma vs two roundings at most
    assert (d.sum(1) == 0).float().mean() > 0.5
    for cfg in [(64, 64, 4, 4), (128, 64, 3, 4), (64, 128, 3, 2)]:
        assert torch.equal(i8gemm.gemm_blk(x8, sx, w8, sb, cfg), y), cfg
    assert torch.equal(i8gemm.gemm_blk(x8[:7], sx[:7], w8, sb), y[:7])
    assert torch.equal(i8gemm.linear_blk(x, w8, sb), y)
    big = i8gemm.linear_blk(torch.cat([x] * 30), w8, sb)
    assert torch.equal(big[:M], y)
