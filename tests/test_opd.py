import json
import math

import pytest
import torch

from src.opd import action_logits, student_teacher_kl
from scripts.run_opd_pilot import validate_teacher_run
from scripts.run_sft_baseline import aggregate_scores, paired_joint_counts


def test_action_positions_include_eos_and_causal_boundary():
    x = torch.arange(1 * 7 * 3).reshape(1, 7, 3)
    assert torch.equal(action_logits(x, 4, 3), x[0, 3:6])
    with pytest.raises(ValueError):
        action_logits(x, 0, 3)
    with pytest.raises(ValueError):
        action_logits(x, 4, 4)
    with pytest.raises(ValueError):
        action_logits(x, 4, 0)


def test_reverse_kl_fp32_gradient_and_teacher_isolation():
    student = torch.tensor([[2., -1.], [-0.5, 1.]], requires_grad=True)
    teacher = torch.tensor([[0., 1.], [1., 0.]], requires_grad=True)
    loss = student_teacher_kl(student, teacher)
    p = student.softmax(-1)
    expected = (p * (student.log_softmax(-1) - teacher.log_softmax(-1))).sum(-1).mean()
    assert torch.allclose(loss, expected)
    loss.backward()
    assert torch.isfinite(student.grad).all() and student.grad.abs().sum() > 0
    assert teacher.grad is None
    # The final row represents EOS and must contribute to the gradient.
    assert student.grad[-1].abs().sum() > 0
    assert loss.dtype == torch.float32


def test_kl_rejects_nonfinite_and_mismatched():
    with pytest.raises(ValueError):
        student_teacher_kl(torch.tensor([[float('nan')]]), torch.zeros(1, 1))
    with pytest.raises(ValueError):
        student_teacher_kl(torch.zeros(1, 2), torch.zeros(2, 2))


def test_teacher_gate_rejects_regression_and_incomplete(tmp_path):
    cfg = {'teacher_id': 'teacher', 'teacher_revision': 'rev', 'dataset_source': 'data',
           'dataset_revision': 'v', 'seed': 42, 'validation_fraction': .1, 'test_fraction': .1}
    teacher_cfg = dict(model_id='teacher', model_revision='rev', dataset_source='data', dataset_revision='v',
                       seed=42, validation_fraction=.1, test_fraction=.1, quantization='nf4', max_steps=64,
                       gradient_accumulation_steps=4, generation_eval_split='validation', evaluate_base_model=True)
    def write(name, obj):
        (tmp_path / name).write_text(json.dumps(obj), encoding='utf-8')
    before = [{'id': i, 'target': [], 'scores': {'joint_match': True}} for i in range(32)]
    after = [{'id': i, 'target': [], 'scores': {'joint_match': i != 0}} for i in range(32)]
    write('status.json', {'status': 'complete'})
    write('config.json', teacher_cfg)
    write('provenance.json', {'dataset_sha256': 'hash', 'git': {'commit': 'abc', 'dirty': False}})
    write('train_history.json', [{'step': i, 'loss': 1., 'gradient_norm': 1.} for i in range(1, 65)])
    write('split_manifest.json', {'tokenization': {'validation': {'kept_ids': list(range(32))}}})
    write('base_predictions.json', before)
    write('predictions.json', after)
    write('metrics.json', {'adapter_reloaded': True, 'validation': {'loss': 1.},
                           'base_metrics': aggregate_scores(before), 'metrics': aggregate_scores(after),
                           'paired_joint': paired_joint_counts(before, after)})
    with pytest.raises(ValueError, match='declined'):
        validate_teacher_run(tmp_path, cfg, 'hash')
    write('status.json', {'status': 'incomplete'})
    with pytest.raises(ValueError, match='incomplete'):
        validate_teacher_run(tmp_path, cfg, 'hash')


def test_fixed_shape_causal_smoke_detects_future_leak():
    from types import SimpleNamespace
    from scripts.run_opd_pilot import smoke_prefix
    class Model:
        def __init__(self, leak=False):
            self.leak = leak
        def __call__(self, input_ids, use_cache, logits_to_keep):
            x = input_ids.float()
            if self.leak:
                x = x + x.sum(dim=1, keepdim=True)
            else:
                x = x.cumsum(dim=1)
            logits = torch.stack((x, -x, x * .25, x * .5, x * .75, x * .1, x * .2, x * .3), dim=-1)
            return SimpleNamespace(logits=logits[:, -logits_to_keep:] if isinstance(logits_to_keep, int) else logits[:, logits_to_keep])
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    smoke = smoke_prefix(Model(), ids, 3, 2)
    assert [item['logit_position'] for item in smoke['checks']] == [2, 3]
    assert all(item['fixed_shape_causal_max_absolute_logit_difference'] == 0 for item in smoke['checks'])
    with pytest.raises(ValueError, match='causality'):
        smoke_prefix(Model(leak=True), ids, 3, 2)


def test_validation_offset_skips_eligible_ids_without_changing_train(monkeypatch):
    from scripts import run_opd_pilot as runner
    monkeypatch.setattr(runner, 'encode_sample', lambda tokenizer, sample, length: None if sample['id'] == 15 else {'labels': [1]})
    monkeypatch.setattr(runner, 'prompt_ids', lambda tokenizer, sample: [1])
    cfg = {'seed': 42, 'max_steps': 2, 'max_length': 10, 'max_prompt_tokens': 10, 'eval_samples': 4}
    splits = {'train': [{'id': i} for i in range(10)], 'validation': [{'id': i} for i in range(10, 30)]}
    manifest = {'tokenization': {'train': {'kept_ids': [0]}, 'validation': {'kept_ids': [10]}}}
    teacher = {'tokenization': {'train': {'kept_ids': [1]}, 'validation': {'kept_ids': [11]}}}
    first = runner.selected_samples(cfg, None, splits, manifest, teacher)
    second = runner.selected_samples({**cfg, 'eval_offset': 4}, None, splits, manifest, teacher)
    assert [x[0]['id'] for x in first[0]] == [x[0]['id'] for x in second[0]]
    assert [x[0]['id'] for x in first[1]] == second[4]
    assert not set(second[4]) & {x[0]['id'] for x in second[1]}
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match='eval_offset'):
            runner.selected_samples({**cfg, 'eval_offset': bad}, None, splits, manifest, teacher)


def test_heldout_selection_is_fixed_across_trial_seeds_and_excludes_prior_ids(monkeypatch):
    from scripts import run_opd_pilot as runner
    monkeypatch.setattr(runner, 'encode_sample', lambda tokenizer, sample, length: None if sample['id'] == 106 else {'labels': [1]})
    monkeypatch.setattr(runner, 'prompt_ids', lambda tokenizer, sample: [1])
    cfg = {'seed': 42, 'eval_seed': 45, 'eval_split': 'test', 'expected_prior_test_count': 2,
           'max_steps': 4, 'max_length': 10, 'max_prompt_tokens': 10, 'eval_samples': 6}
    splits = {'train': [{'id': i} for i in range(30)], 'test': [{'id': i} for i in range(100, 120)]}
    manifest = {'tokenization': {'train': {'kept_ids': [0]}, 'test': {'kept_ids': [100, 101]}}}
    teacher = {'tokenization': {'train': {'kept_ids': [1]}}}
    selections = [runner.selected_samples({**cfg, 'trial_seed': seed}, None, splits, manifest, teacher)
                  for seed in (42, 43, 44)]
    eval_ids = [[row[0]['id'] for row in selection[1]] for selection in selections]
    train_ids = [[row[0]['id'] for row in selection[0]] for selection in selections]
    assert eval_ids[0] == eval_ids[1] == eval_ids[2]
    assert len(set(map(tuple, train_ids))) == 3
    assert not set(eval_ids[0]) & {100, 101, 106}
    assert all(not set(ids) & {0, 1} for ids in train_ids)
    assert selections[0] == runner.selected_samples({**cfg, 'trial_seed': 42}, None, splits, manifest, teacher)
    for bad in ([100], [100, 100], [100, 999]):
        bad_manifest = {'tokenization': {'train': {'kept_ids': [0]}, 'test': {'kept_ids': bad}}}
        with pytest.raises(ValueError, match='manifest'):
            runner.selected_samples(cfg, None, splits, bad_manifest, teacher)
    with pytest.raises(ValueError, match='Insufficient independent test'):
        runner.selected_samples({**cfg, 'eval_samples': 100}, None, splits, manifest, teacher)


def test_matching_selection_shift_eos_rng_and_replay():
    import random
    from scripts.run_opd_pilot import matching_selection
    labels = [99, -100, 10, 11, 12]  # index 0 is never a shifted target; 12 is EOS
    random.seed(12)
    state = random.getstate()
    first = matching_selection(labels, 5, 42, 1)
    assert random.getstate() == state
    assert first == matching_selection(labels, 5, 42, 1)
    assert first['quota'] == 3 and first['sft_label_indices'] == [2, 3, 4]
    assert len(set(first['opd_action_indices'])) == 3
    eos = matching_selection(labels, 1, 42, 1)
    assert eos['opd_action_indices'] == [0] and eos['quota'] == 1
    with pytest.raises(ValueError, match='at least one'):
        matching_selection([-100, -100], 2, 42, 1)


def test_matching_masks_only_selected_losses():
    import torch.nn.functional as F
    from scripts.run_opd_pilot import mask_sft_labels
    encoded = {'input_ids': [1, 2, 3, 4], 'labels': [-100, 0, 1, 2]}
    masked = mask_sft_labels(encoded, [1, 3])
    assert masked['input_ids'] == encoded['input_ids']
    assert encoded['labels'] == [-100, 0, 1, 2]
    assert masked['labels'] == [-100, 0, -100, 2]
    logits = torch.randn(3, 3, requires_grad=True)
    loss = F.cross_entropy(logits, torch.tensor(masked['labels'][1:]), ignore_index=-100)
    loss.backward()
    assert logits.grad[1].abs().sum() == 0
    assert logits.grad[[0, 2]].abs().sum() > 0
    student = torch.randn(4, 3, requires_grad=True)
    teacher = torch.randn(4, 3)
    student_teacher_kl(student[[0, 3]], teacher[[0, 3]]).backward()
    assert student.grad[[1, 2]].abs().sum() == 0
    assert student.grad[[0, 3]].abs().sum() > 0
    with pytest.raises(ValueError):
        mask_sft_labels(encoded, [0])


def test_completed_test_exclusions_fail_closed_and_select_disjoint(tmp_path, monkeypatch):
    from scripts import run_opd_pilot as runner
    cfg = {'student_id': 'student', 'student_revision': 's', 'teacher_id': 'teacher', 'teacher_revision': 't',
           'dataset_source': 'data', 'dataset_revision': 'v', 'seed': 42,
           'validation_fraction': .1, 'test_fraction': .1, 'eval_split': 'test',
           'require_test_exclusions': True, 'eval_seed': 45, 'eval_samples': 3,
           'expected_prior_test_count': 1, 'max_steps': 2, 'max_length': 10, 'max_prompt_tokens': 10}
    prior = tmp_path / 'prior'
    prior.mkdir()
    def write(name, value):
        p = prior / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value), encoding='utf-8')
    write('status.json', {'status': 'complete'})
    write('config.json', {**cfg, 'eval_samples': 2})
    write('provenance.json', {'dataset_sha256': 'datahash', 'baseline_files_sha256': {'split_manifest.json': 'splithash'},
                              'git': {'commit': 'abc', 'dirty': False}})
    write('selection.json', {'eval_split': 'test', 'eval_ids': [101, 102]})
    for name in ('starting_predictions.json', 'opd/predictions.json', 'continued_sft/predictions.json'):
        write(name, [{'id': 101}, {'id': 102}])
    cfg['required_test_selection_sha256'] = runner.sha256(prior / 'selection.json')
    test_ids = set(range(100, 115))
    excluded, evidence = runner.validate_test_exclusions([prior], cfg, 'datahash', 'splithash', test_ids)
    assert excluded == {101, 102} and evidence[0]['selection_sha256'] == cfg['required_test_selection_sha256']
    monkeypatch.setattr(runner, 'encode_sample', lambda *args: {'labels': [1]})
    monkeypatch.setattr(runner, 'prompt_ids', lambda *args: [1])
    splits = {'train': [{'id': i} for i in range(10)], 'test': [{'id': i} for i in sorted(test_ids)]}
    manifest = {'tokenization': {'train': {'kept_ids': [0]}, 'test': {'kept_ids': [100]}}}
    teacher = {'tokenization': {'train': {'kept_ids': [1]}}}
    choices = [runner.selected_samples({**cfg, 'trial_seed': seed}, None, splits, manifest, teacher, excluded)[1] for seed in (42, 43, 44)]
    ids = [[r[0]['id'] for r in group] for group in choices]
    assert ids[0] == ids[1] == ids[2] and not set(ids[0]) & {100, 101, 102}
    with pytest.raises(ValueError, match='required'):
        runner.validate_test_exclusions([], cfg, 'datahash', 'splithash', test_ids)
    with pytest.raises(ValueError, match='hash differs'):
        runner.validate_test_exclusions([prior], cfg, 'wrong', 'splithash', test_ids)
    with pytest.raises(ValueError, match='hash differs'):
        runner.validate_test_exclusions([prior], cfg, 'datahash', 'wrong', test_ids)
    with pytest.raises(ValueError, match='selection is missing'):
        runner.validate_test_exclusions([prior], {**cfg, 'required_test_selection_sha256': 'wrong'}, 'datahash', 'splithash', test_ids)
    write('status.json', {'status': 'failed'})
    with pytest.raises(ValueError, match='not complete'):
        runner.validate_test_exclusions([prior], cfg, 'datahash', 'splithash', test_ids)
    write('status.json', {'status': 'complete'})
    write('selection.json', {'eval_split': 'test', 'eval_ids': [101, 101]})
    with pytest.raises(ValueError, match='selection is invalid'):
        runner.validate_test_exclusions([prior], cfg, 'datahash', 'splithash', test_ids)


def test_fixed_matching_quota_and_short_trajectory_failure():
    from scripts.run_opd_pilot import matching_selection
    labels = [-100] + list(range(20))
    fixed = matching_selection(labels, 25, 42, 1, 16)
    assert fixed['quota'] == len(fixed['opd_action_indices']) == len(fixed['sft_label_indices']) == 16
    assert fixed == matching_selection(labels, 25, 42, 1, 16)
    assert matching_selection(labels, 25, 42, 1)['quota'] == 20
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match='positive integer'):
            matching_selection(labels, 25, 42, 1, invalid)
    with pytest.raises(ValueError, match='exceeds available positions'):
        matching_selection(labels, 15, 42, 1, 16)
    with pytest.raises(ValueError, match='exceeds available positions'):
        matching_selection([-100] + list(range(15)), 25, 42, 1, 16)
