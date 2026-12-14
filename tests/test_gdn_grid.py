"""The Gated DeltaNet recurrent kernel's launch grid: (V blocks, heads, segments). With the segments folded into the second axis
(n * HV) a batch of more than 1,365 short segments, e.g. the option branches of a call with a few thousand options, exceeded
CUDA's 65,535 and failed with "Triton Error [CUDA]: invalid argument". Needs a GPU; skipped without one."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

H, HV, K, V = 16, 48, 128, 128


def _data(lens, dev):
    T = int(sum(lens))
    q = torch.nn.functional.normalize(torch.randn(1, T, H, K, device=dev), dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(1, T, H, K, device=dev), dim=-1).to(torch.bfloat16)
    v = torch.randn(1, T, HV, V, device=dev).to(torch.bfloat16)
    g = (-torch.rand(1, T, HV, device=dev) * 0.2).float()
    beta = torch.rand(1, T, HV, device=dev).float()
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), 0)), dtype=torch.int64)
    return q, k, v, g, beta, cu


def test_recurrent_runs_past_1365_segments_and_matches_two_halves():
    from spinf_serve.models.qwen35 import gdn

    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    lens = torch.randint(1, 5, (1400,)).tolist()
    q, k, v, g, beta, cu = _data(lens, dev)

    def rec(sl, cu):
        return gdn.recurrent(q[:, sl], k[:, sl], v[:, sl], g[:, sl], beta[:, sl], K**-0.5, cu.to(dev), len(cu) - 1)

    whole = rec(slice(None), cu)
    h = int(cu[700])
    halves = torch.cat([rec(slice(0, h), cu[:701]), rec(slice(h, None), cu[700:] - h)], 1)
    torch.cuda.synchronize()
    assert torch.equal(whole, halves)
