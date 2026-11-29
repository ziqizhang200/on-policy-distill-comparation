import math

import pytest
import torch

from src.opd import student_teacher_divergence, student_teacher_kl


def reference(q_logits, p_logits, kind, weight=0.5):
    q = torch.softmax(q_logits.double(), dim=-1)
    p = torch.softmax(p_logits.detach().double(), dim=-1)
    if kind == 'reverse_kl': return torch.distributions.kl_divergence(torch.distributions.Categorical(probs=q), torch.distributions.Categorical(probs=p)).mean()
    if kind == 'forward_kl': return torch.distributions.kl_divergence(torch.distributions.Categorical(probs=p), torch.distributions.Categorical(probs=q)).mean()
    if kind == 'mixed_kl': return weight * reference(q_logits, p_logits, 'forward_kl') + (1-weight) * reference(q_logits, p_logits, 'reverse_kl')
    m = (p + q) / 2
    return ((torch.special.xlogy(p, p / m) + torch.special.xlogy(q, q / m)).sum(-1) / 2).mean()


@pytest.mark.parametrize('kind', ['reverse_kl', 'forward_kl', 'js', 'mixed_kl'])
def test_value_and_student_gradient_against_double_reference(kind):
    q = torch.tensor([[2., -1., .2], [-.4, 1.2, .7]], requires_grad=True)
    p = torch.tensor([[.1, .8, -.7], [1., -.2, .3]], requires_grad=True)
    loss = student_teacher_divergence(q, p, divergence=kind, forward_weight=.3)
    gradient, = torch.autograd.grad(loss, q, retain_graph=True)
    ref = reference(q, p, kind, .3)
    expected, = torch.autograd.grad(ref, q)
    assert torch.allclose(loss.double(), ref, atol=2e-7)
    assert torch.allclose(gradient, expected, atol=2e-7)
    loss.backward()
    assert p.grad is None


@pytest.mark.parametrize('kind', ['reverse_kl', 'forward_kl', 'js', 'mixed_kl'])
def test_equal_and_extreme_distributions(kind):
    q = torch.tensor([[3., -2., .5]], requires_grad=True)
    p = q.detach().clone().requires_grad_()
    loss = student_teacher_divergence(q, p, divergence=kind)
    grad, = torch.autograd.grad(loss, q)
    assert abs(loss.item()) < 1e-6 and grad.abs().max() < 1e-6
    q = torch.tensor([[1000., -1000., 0.]], requires_grad=True)
    p = torch.tensor([[-1000., 1000., 0.]], requires_grad=True)
    loss = student_teacher_divergence(q, p, divergence=kind)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(q.grad).all() and p.grad is None


def test_js_symmetric_bounded_and_mixed_endpoints():
    q = torch.tensor([[1., -2., .1], [-2., 1., .3]])
    p = torch.tensor([[-1., 3., .2], [2., -.5, .1]])
    js = student_teacher_divergence(q, p, divergence='js')
    assert 0 <= js <= math.log(2)
    assert torch.allclose(js, student_teacher_divergence(p, q, divergence='js'))
    for weight, kind in [(0., 'reverse_kl'), (1., 'forward_kl')]:
        assert torch.allclose(student_teacher_divergence(q, p, divergence='mixed_kl', forward_weight=weight), student_teacher_divergence(q, p, divergence=kind))


def test_legacy_default_value_and_gradient():
    q = torch.tensor([[.4, -1., 2.]], requires_grad=True)
    p = torch.tensor([[1., .5, -1.]])
    logq = q.log_softmax(-1)
    old = (logq.exp() * (logq - p.log_softmax(-1))).sum(-1).mean()
    actual = student_teacher_kl(q, p)
    assert torch.equal(actual, old)
    assert torch.equal(torch.autograd.grad(actual, q, retain_graph=True)[0], torch.autograd.grad(old, q)[0])


def test_reject_invalid_inputs():
    good = torch.ones(2, 3)
    for kind in ('bad', None):
        with pytest.raises(ValueError): student_teacher_divergence(good, good, divergence=kind)
    for alpha in (-.1, 1.1, float('nan'), float('inf'), True, '0.5'):
        with pytest.raises(ValueError): student_teacher_divergence(good, good, forward_weight=alpha)
    for q, p in [(torch.empty(0, 3), torch.empty(0, 3)), (good, torch.ones(3, 2)), (torch.tensor([[float('nan')]]), torch.ones(1, 1)), (good[0], good[0])]:
        with pytest.raises(ValueError): student_teacher_divergence(q, p)


def test_config_controls_unchanged():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / 'configs'
    base = json.loads((root / '2026-11-29-matched-opd-sft-06b-4b-config.json').read_text())
    for name in ('forward_kl', 'js', 'mixed_kl'):
        config = json.loads((root / f'divergence_{name}_matched_06b_4b.json').read_text())
        assert config.pop('divergence') == name
        assert config.pop('forward_weight') == .5
        assert config == base
