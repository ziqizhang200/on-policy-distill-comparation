import copy
import json
import math
from types import SimpleNamespace

import pytest
import torch

from scripts import run_kl_mechanism as trainer
from src.kl_mechanism import fixed_mixed_kl


@pytest.mark.parametrize('weight', [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0])
def test_fixed_loss_and_analytic_student_gradient(weight):
    p = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    q = torch.tensor([[0.5, 0.25, 0.25], [0.2, 0.5, 0.3]])
    student = q.log().requires_grad_()
    teacher = p.log().requires_grad_()
    loss, metadata = fixed_mixed_kl(student, teacher, forward_weight=weight)

    forward = (p * (p.log() - q.log())).sum(-1)
    reverse = (q * (q.log() - p.log())).sum(-1)
    expected = (weight * forward + (1 - weight) * reverse).mean()
    forward_gradient = q - p
    reverse_gradient = q * (q.log() - p.log() - reverse[:, None])
    expected_gradient = (weight * forward_gradient + (1 - weight) * reverse_gradient) / len(q)
    loss.backward()

    torch.testing.assert_close(loss, expected, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(student.grad, expected_gradient, atol=1e-7, rtol=1e-6)
    assert teacher.grad is None
    assert metadata == {'type': 'fixed_mixed_kl', 'forward_weight': weight, 'positions': 2}
    assert loss.dtype == torch.float32


@pytest.mark.parametrize('weight', [True, None, '0.5', -0.1, 1.1, math.nan, math.inf, -math.inf])
def test_fixed_rejects_invalid_weights(weight):
    x = torch.zeros((1, 2))
    with pytest.raises(ValueError):
        fixed_mixed_kl(x, x, forward_weight=weight)


@pytest.mark.parametrize('student,teacher', [
    (torch.empty((0, 3)), torch.empty((0, 3))),
    (torch.empty((2, 0)), torch.empty((2, 0))),
    (torch.zeros(3), torch.zeros(3)),
    (torch.zeros((1, 3)), torch.zeros((2, 3))),
    (torch.tensor([[math.nan, 0.0]]), torch.zeros((1, 2))),
    (torch.zeros((1, 2)), torch.tensor([[math.inf, 0.0]])),
])
def test_fixed_rejects_invalid_logits(student, teacher):
    with pytest.raises(ValueError):
        fixed_mixed_kl(student, teacher, forward_weight=0.5)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_extreme_logits_and_bfloat16_remain_finite(device):
    student = torch.tensor([[1000., -1000., 0.], [-1000., 1000., 0.]],
                           device=device, dtype=torch.bfloat16, requires_grad=True)
    teacher = torch.tensor([[-1000., 1000., 0.], [1000., -1000., 0.]],
                           device=device, dtype=torch.bfloat16, requires_grad=True)
    loss, _ = fixed_mixed_kl(student, teacher, forward_weight=0.25)
    loss.backward()
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    assert torch.isfinite(student.grad).all() and teacher.grad is None


def make_plan():
    return {'config': {'learning_rate': 0.001},
            'trial': {'fixed_weights': dict(trainer.FIXED_KL_WEIGHTS),
                      'order': [[init, branch] for init in ('32', '256')
                                for branch in trainer.FIXED_KL_WEIGHTS]}}


def test_fixed_arms_require_explicit_frozen_plan():
    plan = make_plan()
    for init in ('32', '256'):
        for branch, weight in trainer.FIXED_KL_WEIGHTS.items():
            assert trainer.fixed_weight_for_plan(plan, init, branch) == weight
    assert trainer.fixed_weight_for_plan({}, '32', 'gap') is None
    for bad in ({}, {'trial': {'routes': ['gap', 'uniform', 'js']}},
                {'trial': {'fixed_weights': {'fixed_050': 0.5}, 'order': [['32', 'fixed_050']]}},
                {'trial': {'fixed_weights': dict(trainer.FIXED_KL_WEIGHTS), 'order': []}}):
        with pytest.raises(ValueError):
            trainer.fixed_weight_for_plan(bad, '32', 'fixed_050')


def valid_records():
    plan = make_plan()
    metadata = {'objective': 'fixed_mixed_kl', 'forward_weight': 0.5}
    config = {**plan['config'], 'init': '32', 'branch': 'fixed_050', **metadata}
    provenance = dict(metadata)
    metrics = {**metadata, 'steps': 1, 'target_tokens': 2, 'optimizer': 'AdamW',
               'learning_rate': plan['config']['learning_rate']}
    trajectories = [{'prompt_token_ids': [10, 11], 'action_token_ids': [2, 3],
                     'logit_positions': [1, 2], 'student_action_log_probs': [-1., -1.],
                     'teacher_action_log_probs': [-1., -1.],
                     'objective': {'type': 'fixed_mixed_kl', 'forward_weight': 0.5, 'positions': 2}}]
    return plan, config, provenance, metrics, trajectories


@pytest.mark.parametrize('change', ['config', 'provenance', 'metrics', 'objective',
                                    'positions', 'token_count', 'routing'])
def test_fixed_run_rejects_mismatched_metadata(change):
    plan, config, provenance, metrics, trajectories = copy.deepcopy(valid_records())
    trainer.validate_fixed_run(plan, '32', 'fixed_050', config, provenance, metrics, trajectories)
    if change == 'config':
        config['forward_weight'] = 0.25
    elif change == 'provenance':
        provenance['forward_weight'] = 0.25
    elif change == 'metrics':
        metrics['forward_weight'] = 0.25
    elif change == 'objective':
        trajectories[0]['objective']['forward_weight'] = 0.25
    elif change == 'positions':
        trajectories[0]['logit_positions'] = [0, 1]
    elif change == 'token_count':
        metrics['target_tokens'] = 1
    else:
        trajectories[0]['routing'] = {'k': 1}
    with pytest.raises(ValueError):
        trainer.validate_fixed_run(plan, '32', 'fixed_050', config, provenance, metrics, trajectories)


def test_training_path_uses_fixed_objective_and_preserves_sampling(monkeypatch, tmp_path):
    """Exercise the real training loop with tiny CPU models, not real experiment data."""
    class FakeCuda:
        is_available = staticmethod(lambda: True)
        is_bf16_supported = staticmethod(lambda: True)
        get_device_name = staticmethod(lambda _: 'test device')
        reset_peak_memory_stats = staticmethod(lambda: None)
        max_memory_allocated = staticmethod(lambda: 0)
        max_memory_reserved = staticmethod(lambda: 0)

    class TorchProxy:
        cuda = FakeCuda()
        device = staticmethod(lambda _: torch.device('cpu'))

        def __getattr__(self, name):
            return getattr(torch, name)

    class TinyModel(torch.nn.Module):
        def __init__(self, logits):
            super().__init__()
            self.values = torch.nn.Parameter(torch.tensor(logits))
            self.config = SimpleNamespace(use_cache=False)
            self.generate_options = None

        def generate(self, *, input_ids, attention_mask, **kwargs):
            self.generate_options = kwargs
            assert torch.equal(attention_mask, torch.ones_like(input_ids))
            return torch.cat([input_ids, torch.tensor([[1, 0]])], dim=1)

        def forward(self, *, input_ids, use_cache, logits_to_keep):
            assert logits_to_keep.tolist() == [1, 2]
            return SimpleNamespace(logits=self.values.unsqueeze(0))

        def save_pretrained(self, path):
            path.mkdir()
            (path / 'adapter.bin').write_bytes(b'tiny test adapter')

    student = TinyModel([[0.7, -0.1, 0.2], [0.4, 0.8, -0.3]])
    teacher = TinyModel([[0.1, 0.2, 0.9], [-0.5, 0.3, 0.6]])
    student_before, teacher_before = student.values.detach().clone(), teacher.values.detach().clone()
    plan = make_plan()
    plan.update({'runs_root': str(tmp_path / 'runs'), 'cohort_sha256': 'cohort',
                 'teacher_run': str(tmp_path / 'teacher'),
                 'inits': {'32': {'adapter': str(tmp_path / 'initial-adapter')}}})
    cfg = {**plan['config'], 'teacher_id': 'teacher', 'teacher_revision': 'test',
           'rollout_max_new_tokens': 2}
    plan['config'] = cfg
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps(plan), encoding='utf-8')
    tokenizer = SimpleNamespace(eos_token_id=0, decode=lambda actions, **kwargs: 'sample output')
    sample = {'id': 'one'}
    monkeypatch.setattr(trainer, 'torch', TorchProxy())
    monkeypatch.setattr(trainer, 'load_inputs', lambda *args: (plan, cfg, tokenizer, [(sample, None)], [], {}))
    monkeypatch.setattr(trainer, 'load_student', lambda *args: student)
    monkeypatch.setattr(trainer, 'load_base', lambda *args: teacher)
    monkeypatch.setattr(trainer, 'prepare_model_for_kbit_training', lambda model, **kwargs: model)
    monkeypatch.setattr(trainer, 'PeftModel', SimpleNamespace(from_pretrained=lambda *args, **kwargs: teacher))
    monkeypatch.setattr(trainer, 'git_state', lambda: {'commit': 'test', 'dirty': False})
    monkeypatch.setattr(trainer, 'prompt_ids', lambda *args: [10, 11])
    monkeypatch.setattr(trainer, 'score_output', lambda *args: {'joint_match': False})
    monkeypatch.setattr(trainer, 'smoke_prefix', lambda *args: {'passed': True})
    seeds = []
    monkeypatch.setattr(trainer, 'set_seed', seeds.append)

    output = tmp_path / 'runs' / '32-fixed_025'
    trainer.train_arm(plan_path, '32', 'fixed_025', output)
    row = json.loads((output / 'training' / 'trajectories.json').read_text())[0]
    config = json.loads((output / 'config.json').read_text())
    provenance = json.loads((output / 'provenance.json').read_text())
    metrics = json.loads((output / 'training_metrics.json').read_text())
    expected, _ = fixed_mixed_kl(student_before, teacher_before, forward_weight=0.25)
    assert row['loss'] == pytest.approx(expected.item(), abs=1e-7)
    assert row['objective'] == {'type': 'fixed_mixed_kl', 'forward_weight': 0.25, 'positions': 2}
    assert 'routing' not in row
    assert student.generate_options == {'do_sample': True, 'temperature': 1.0, 'top_k': 0,
                                        'top_p': 1.0, 'max_new_tokens': 2, 'pad_token_id': 0}
    assert seeds == [42]
    trainer.validate_fixed_run(plan, '32', 'fixed_025', config, provenance, metrics, [row])
    assert json.loads((output / 'status.json').read_text())['status'] == 'complete'
    assert teacher.values.grad is None and not teacher.values.requires_grad
