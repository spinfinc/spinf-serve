"""models/qwen4moe/hc.py against a literal transcription of Qwen4ExpTextGatedResidual (random weights): the block input, the
injection weights, the residual update and the final mixer"""

import pytest

from spinf_serve.models.qwen4moe import hc

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from test_qwen4_ple import RefRMSNorm  # noqa: E402


class RefGatedResidual(torch.nn.Module):
    def __init__(self, H, S, R, use_combine=True, eps=1e-6):
        super().__init__()
        self.hc_count, self.hidden_size = S, H
        self.hc_norm = RefRMSNorm(S * H, H, eps)
        self.input_mix_weight_down = torch.nn.Linear(S * H, R, bias=False)
        self.input_mix_weight_up = torch.nn.Linear(R, S * H, bias=False)
        self.block_inject_weight = torch.nn.Linear(S * H, S, bias=False) if use_combine else None

    def forward(self, hyper_input):
        hyper_input_normed = self.hc_norm(hyper_input)
        input_mix_weight = F.silu(self.input_mix_weight_down(hyper_input_normed) / self.hc_count)
        input_mix_weight = torch.sigmoid(self.input_mix_weight_up(input_mix_weight))
        input_mix_weight = input_mix_weight.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (input_mix_weight * hyper_input_normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = 2 * torch.sigmoid(self.block_inject_weight(hyper_input_normed) / self.hc_count)
        return mixed_input, hyper_input, injection_weights


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gated_residual_matches_the_reference(dtype):
    torch.manual_seed(0)
    H, S, R, T = 16, 4, 8, 9
    ref = RefGatedResidual(H, S, R).to(dtype)
    x = (torch.randn(T, S * H) * 3).to(dtype)
    out = torch.randn(T, H).to(dtype)
    with torch.no_grad():
        mixed, hyper, inj = ref(x)
        want = hyper + (out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        got_mixed, got_inj = hc.gated_residual(
            x, ref.hc_norm.weight, ref.input_mix_weight_down.weight, ref.input_mix_weight_up.weight, ref.block_inject_weight.weight, H, 1e-6
        )
        got = hc.inject(x, out, got_inj)
    assert got_mixed.dtype == dtype and got_mixed.shape == (T, H) and got_inj.shape == (T, S)
    assert torch.equal(got_mixed, mixed) and torch.equal(got_inj, inj) and torch.equal(got, want)  # the same ops in the same order
    assert bool((got_inj > 0).all()) and bool((got_inj < 2).all())


def test_final_mixer_has_no_injection():
    torch.manual_seed(1)
    H, S, R, T = 8, 4, 4, 5
    ref = RefGatedResidual(H, S, R, use_combine=False)
    x = torch.randn(T, S * H)
    with torch.no_grad():
        want = ref(x)
        got, inj = hc.gated_residual(x, ref.hc_norm.weight, ref.input_mix_weight_down.weight, ref.input_mix_weight_up.weight, None, H, 1e-6)
    assert inj is None and torch.equal(got, want)


def test_group_norm_is_per_stream():
    torch.manual_seed(2)
    x = torch.randn(3, 2 * 6)
    x[:, 6:] *= 100  # the second stream's scale must not leak into the first
    w = torch.zeros(12)
    n = hc.group_rms_norm(x, w, 6, 1e-6)
    assert torch.allclose(n[:, :6].pow(2).mean(-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(n[:, 6:].pow(2).mean(-1), torch.ones(3), atol=1e-5)
    assert torch.equal(n[:, :6], hc.group_rms_norm(x[:, :6], w[:6], 6, 1e-6))
