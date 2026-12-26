import pytest
import torch

from src.opd import sampled_action_loss


@pytest.mark.parametrize('objective,correct', [('ssa', True), ('ssa', False), ('sampled_reverse_kl', True)])
def test_sampled_surrogate_value_gradient_and_gate(objective, correct):
    q = torch.tensor([[2., 0.], [0., 2.], [0., 0.]], requires_grad=True)
    p = torch.tensor([[0., 2.], [2., 0.], [0., 0.]], requires_grad=True)
    actions = torch.tensor([0, 0, 0])
    loss, info = sampled_action_loss(q, p, actions, objective=objective, correct=correct, tau=1.)
    logq = q.log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    logp = p.detach().log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    delta = (logq - logp).detach()
    signal = delta.clone()
    if objective == 'ssa' and correct:
        signal[0] = delta[0] / (delta[0] + 1)
    expected = (logq * signal).mean()
    assert torch.allclose(loss, expected)
    assert torch.allclose(torch.autograd.grad(loss, q, retain_graph=True)[0], torch.autograd.grad(expected, q)[0])
    loss.backward()
    assert p.grad is None
    assert info['conflict_count'] == 1
    assert info['anchored_count'] == int(objective == 'ssa' and correct)
    assert info['signal'] == pytest.approx(signal.tolist())


def test_validation_and_zero_signal():
    q = torch.zeros(2, 3, requires_grad=True)
    p = torch.zeros_like(q)
    actions = torch.tensor([0, 2])
    loss, info = sampled_action_loss(q, p, actions, objective='ssa', correct=True)
    loss.backward()
    assert loss.item() == 0 and not q.grad.any() and info['anchored_count'] == 0
    for tau in (0, -1, float('inf'), float('nan'), True):
        with pytest.raises(ValueError): sampled_action_loss(q, p, actions, objective='ssa', correct=True, tau=tau)
    for invalid in (torch.tensor([0]), torch.tensor([0, 3]), torch.tensor([0., 1.])):
        with pytest.raises(ValueError): sampled_action_loss(q, p, invalid, objective='ssa', correct=True)


def test_rollout_route_uses_strict_score_and_causally_shifted_actions():
    from scripts.run_opd_pilot import sampled_rollout_objective
    from src.opd import action_logits
    # Prompt has two tokens; positions 1 and 2 predict generated IDs 0 and 1.
    logits = torch.tensor([[[0., 0.], [2., 0.], [0., 2.], [9., -9.]]], requires_grad=True)
    teacher = torch.tensor([[[0., 0.], [0., 2.], [2., 0.], [-9., 9.]]])
    sequence = torch.tensor([[1, 1, 0, 1]])
    q = action_logits(logits, 2, 2)
    p = action_logits(teacher, 2, 2)
    actions = sequence[0, 2:]
    sample = {'calls': [{'name': 'f', 'arguments': {'x': 1}}]}
    config = {'divergence': 'ssa', 'ssa_tau': 1.0}
    text = '<tool_call>{"name":"f","arguments":{"x":1}}</tool_call>'
    _, scores, diag = sampled_rollout_objective(q, p, actions, text, sample, config)
    assert scores['joint_match'] and diag['conflict_count'] == diag['anchored_count'] == 2
    assert diag['delta'] == pytest.approx([2., 2.])
    _, scores, diag = sampled_rollout_objective(q, p, actions, text.replace('1', '2'), sample, config)
    assert not scores['joint_match'] and diag['anchored_count'] == 0
    assert diag['signal'] == pytest.approx([2., 2.])


@pytest.mark.parametrize('correct,expected', [(True, [0., -2., 0.]), (False, [2., 0., 0.])])
def test_opdvr_gates_both_signs_and_detaches(correct, expected):
    q = torch.tensor([[2., 0.], [0., 2.], [0., 0.]], requires_grad=True)
    p = torch.tensor([[0., 2.], [2., 0.], [0., 0.]], requires_grad=True)
    actions = torch.tensor([0, 0, 0])
    loss, diag = sampled_action_loss(q, p, actions, objective='opdvr', correct=correct)
    logq = q.log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    reference = (logq * torch.tensor(expected)).mean()
    assert loss.item() == pytest.approx(reference.item())
    assert torch.allclose(torch.autograd.grad(loss, q, retain_graph=True)[0], torch.autograd.grad(reference, q)[0])
    loss.backward()
    assert p.grad is None and diag['removed_nonzero_count'] == 1
    assert diag['signal'] == pytest.approx(expected)


def test_opdvr_rollout_gate_and_zero_gradient():
    from scripts.run_opd_pilot import sampled_rollout_objective
    q = torch.tensor([[2., 0.]], requires_grad=True)
    p = torch.tensor([[0., 2.]])
    sample = {'calls': [{'name': 'f', 'arguments': {}}]}
    config = {'divergence': 'opdvr', 'ssa_tau': 1.}
    text = '<tool_call>{"name":"f","arguments":{}}</tool_call>'
    loss, scores, diag = sampled_rollout_objective(q, p, torch.tensor([0]), text, sample, config)
    loss.backward()
    assert scores['joint_match'] and diag['removed_nonzero_count'] == 1 and not q.grad.any()
    _, scores, diag = sampled_rollout_objective(q, p, torch.tensor([0]), text.replace('"f"', '"g"'), sample, config)
    assert not scores['joint_match'] and diag['removed_nonzero_count'] == 0 and diag['signal'] == pytest.approx([2.])
