import json
from pathlib import Path
import subprocess

import pytest

from scripts import manage_fixed_kl as manager


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def test_order_pairs_initializations_within_each_weight():
    assert manager.ORDER == [(init, branch) for branch in
        ('fixed_050', 'fixed_025', 'fixed_075', 'fixed_010', 'fixed_090')
        for init in ('32', '256')]


def test_prepare_pins_source_code_and_baselines_and_detects_changes(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(manager, 'CODE_FILES', ('worker.py',))
    monkeypatch.setattr(manager, 'git_state', lambda: {'commit': 'abc', 'dirty': False})
    (tmp_path / 'worker.py').write_text('worker', encoding='utf-8')
    source = {'eval_root': str(tmp_path / 'old'), 'config': {}, 'cohort_path': 'cohort',
              'cohort_sha256': 'cohorthash', 'data_path': 'data', 'dataset_sha256': 'datahash',
              'inits': {}, 'teacher_run': 'teacher', 'teacher_adapter_sha256': {},
              'reuse_path': 'reuse', 'reuse_sha256': 'reusehash'}
    for path in manager.baseline_paths(source):
        write(path, {'status': 'complete'} if path.name == 'status.json' else {})
    source_path = tmp_path / 'source.json'
    write(source_path, source)
    monkeypatch.setattr(manager, 'SOURCE_SHA256', manager.digest(source_path))
    root = tmp_path / 'new'
    plan = manager.prepare(root, source_path)
    assert plan['trial']['order'] == [list(item) for item in manager.ORDER]
    assert plan['trial']['fixed_weights'] == manager.FIXED_WEIGHTS
    assert manager.read(root / 'manager-status.json')['status'] == 'prepared'
    manager.validate_plan(root, plan)
    with pytest.raises(ValueError, match='Root must be new'):
        manager.prepare(root, source_path)
    baseline = manager.baseline_paths(source)[0]
    write(baseline, {'status': 'changed'})
    with pytest.raises(ValueError, match='Baseline changed'):
        manager.validate_plan(root, plan)


def test_arm_contract_records_actual_weight_for_both_stages(tmp_path):
    write(tmp_path / 'plan.json', {'plan': 'frozen'})
    plan = {'code_sha256': {'worker.py': 'hash'}, 'config': {'forward_weight': 0.5, 'max_new_tokens': 256}}
    directory = manager.arm_contract(tmp_path, plan, '32', 'fixed_025')
    contract = manager.read(directory / 'contract.json')
    assert contract['train_config']['forward_weight'] == 0.25
    assert contract['evaluation_config']['forward_weight'] == 0.25
    assert contract['train_config']['objective'] == 'fixed_mixed_kl'
    assert contract['evaluation_config']['do_sample'] is False
    manager.arm_contract(tmp_path, plan, '32', 'fixed_025')
    contract['forward_weight'] = 0.75
    write(directory / 'contract.json', contract)
    with pytest.raises(ValueError, match='contract changed'):
        manager.arm_contract(tmp_path, plan, '32', 'fixed_025')


def fake_attempt(root, init, branch, kind, number, output, *, stderr, result):
    directory = root / 'attempts' / f'{init}-{branch}' / kind / f'{number:04d}'
    directory.mkdir(parents=True)
    (directory / 'stdout.log').write_text('', encoding='utf-8')
    (directory / 'stderr.log').write_text(stderr, encoding='utf-8')
    record = {'outcome': 'running', 'returncode': 0 if result == 'complete' else 1}
    write(directory / 'attempt.json', record)
    write(output / 'status.json', {'status': result})
    (output / 'evidence.txt').write_text(f'attempt-{number}', encoding='utf-8')
    return directory, record


def verify_complete(output):
    if manager.read(output / 'status.json')['status'] != 'complete':
        raise ValueError('not complete')


def test_transient_failure_retries_once_and_archives_output(monkeypatch, tmp_path):
    calls = []
    output = tmp_path / 'runs' / '32-fixed_050'
    def run(root, init, branch, kind, number, dest):
        calls.append(number)
        return fake_attempt(root, init, branch, kind, number, dest,
                            stderr='TimeoutError' if number == 1 else '',
                            result='failed' if number == 1 else 'complete')
    monkeypatch.setattr(manager, 'run_process', run)
    assert manager.run_stage(tmp_path, {}, '32', 'fixed_050', 'train', lambda: verify_complete(output))
    assert calls == [1, 2]
    first = tmp_path / 'attempts' / '32-fixed_050' / 'train' / '0001'
    assert (first / 'failed-output' / 'evidence.txt').read_text() == 'attempt-1'
    assert manager.read(first / 'attempt.json')['classification'] == 'transient'
    assert (output / 'evidence.txt').read_text() == 'attempt-2'


def test_persistent_failure_is_archived_and_not_retried_on_resume(monkeypatch, tmp_path):
    calls = []
    output = tmp_path / 'evaluations' / '32-fixed_050'
    def run(root, init, branch, kind, number, dest):
        calls.append(number)
        return fake_attempt(root, init, branch, kind, number, dest, stderr='ValueError: bad config', result='failed')
    monkeypatch.setattr(manager, 'run_process', run)
    for _ in range(2):
        assert manager.run_stage(tmp_path, {}, '32', 'fixed_050', 'evaluate', lambda: verify_complete(output)) is False
    assert calls == [1]
    assert (tmp_path / 'attempts' / '32-fixed_050' / 'evaluate' / '0001' / 'failed-output' / 'evidence.txt').exists()


def test_transient_retry_is_bounded_and_both_failures_are_preserved(monkeypatch, tmp_path):
    calls = []
    output = tmp_path / 'runs' / '32-fixed_050'
    def run(root, init, branch, kind, number, dest):
        calls.append(number)
        return fake_attempt(root, init, branch, kind, number, dest, stderr='TimeoutError', result='failed')
    monkeypatch.setattr(manager, 'run_process', run)
    assert manager.run_stage(tmp_path, {}, '32', 'fixed_050', 'train', lambda: verify_complete(output)) is False
    assert calls == [1, 2]
    for n in (1, 2):
        path = tmp_path / 'attempts' / '32-fixed_050' / 'train' / f'{n:04d}' / 'failed-output' / 'evidence.txt'
        assert path.read_text() == f'attempt-{n}'


def test_resume_valid_training_runs_only_missing_evaluation(monkeypatch, tmp_path):
    train = tmp_path / 'runs' / '32-fixed_050'
    evaluation = tmp_path / 'evaluations' / '32-fixed_050'
    write(train / 'status.json', {'status': 'complete'})
    calls = []
    def run(root, init, branch, kind, number, dest):
        calls.append(kind)
        return fake_attempt(root, init, branch, kind, number, dest, stderr='', result='complete')
    monkeypatch.setattr(manager, 'run_process', run)
    assert manager.run_stage(tmp_path, {}, '32', 'fixed_050', 'train', lambda: verify_complete(train))
    assert manager.run_stage(tmp_path, {}, '32', 'fixed_050', 'evaluate', lambda: verify_complete(evaluation))
    assert calls == ['evaluate']


def test_completed_output_is_recovered_after_manager_interruption(monkeypatch, tmp_path):
    output = tmp_path / 'runs' / '32-fixed_050'
    attempt = tmp_path / 'attempts' / '32-fixed_050' / 'train' / '0001'
    write(output / 'status.json', {'status': 'complete'})
    write(attempt / 'attempt.json', {'outcome': 'running'})
    monkeypatch.setattr(manager, 'run_process', lambda *args: pytest.fail('must not retrain'))
    assert manager.run_stage(tmp_path, {}, '32', 'fixed_050', 'train', lambda: verify_complete(output))
    record = manager.read(attempt / 'attempt.json')
    assert record['outcome'] == 'complete' and record['recovered'] is True


def test_interrupted_attempt_is_preserved_before_retry(monkeypatch, tmp_path):
    output = tmp_path / 'runs' / '32-fixed_050'
    attempt = tmp_path / 'attempts' / '32-fixed_050' / 'train' / '0001'
    write(attempt / 'attempt.json', {'outcome': 'running'})
    write(output / 'status.json', {'status': 'incomplete'})
    monkeypatch.setattr(manager, 'run_process', lambda root, init, branch, kind, n, dest:
        fake_attempt(root, init, branch, kind, n, dest, stderr='', result='complete'))
    assert manager.run_stage(tmp_path, {}, '32', 'fixed_050', 'train', lambda: verify_complete(output))
    assert manager.read(attempt / 'attempt.json')['outcome'] == 'interrupted'
    assert manager.read(attempt / 'failed-output' / 'status.json')['status'] == 'incomplete'


def test_process_waits_on_launcher_with_file_logs_and_offline_env(monkeypatch, tmp_path):
    captured = {}
    class Process:
        pid = 12345
        def wait(self, timeout):
            captured['timeout'] = timeout
            return 0
    def popen(command, **kwargs):
        captured.update(command=command, kwargs=kwargs)
        return Process()
    monkeypatch.setattr(manager.subprocess, 'Popen', popen)
    monkeypatch.setattr(manager, 'status', lambda *args, **kwargs: None)
    output = tmp_path / 'runs' / '32-fixed_050'
    directory, record = manager.run_process(tmp_path, '32', 'fixed_050', 'train', 1, output)
    assert 'scripts.run_with_monitor' in captured['command']
    assert 'scripts.run_kl_mechanism' in captured['command']
    assert str(tmp_path / 'plan.json') in captured['command']
    assert captured['kwargs']['stdout'] != subprocess.PIPE and captured['kwargs']['stderr'] != subprocess.PIPE
    assert captured['kwargs']['env']['HF_HUB_OFFLINE'] == '1'
    assert captured['kwargs']['env']['TRANSFORMERS_OFFLINE'] == '1'
    assert captured['timeout'] == 15 and record['returncode'] == 0
    assert (directory / 'stdout.log').exists() and (directory / 'stderr.log').exists()


def test_stop_and_existing_lock_prevent_new_children(monkeypatch, tmp_path):
    (tmp_path / 'STOP').touch()
    monkeypatch.setattr(manager, 'run_process', lambda *args: pytest.fail('must not start a child'))
    assert manager.run_stage(tmp_path, {}, '32', 'fixed_050', 'train', lambda: None) is None
    write(tmp_path / 'plan.json', {})
    (tmp_path / 'manager.lock').write_text('other', encoding='ascii')
    with pytest.raises(FileExistsError):
        manager.execute(tmp_path)
    assert (tmp_path / 'manager.lock').read_text(encoding='ascii') == 'other'


def test_active_worker_for_same_plan_is_rejected(monkeypatch, tmp_path):
    plan = tmp_path / 'plan.json'
    class Process:
        info = {'pid': 987654, 'name': 'python.exe'}
        def cmdline(self):
            return ['python.exe', '-m', 'scripts.run_kl_mechanism', '--plan', str(plan)]
    monkeypatch.setattr(manager.psutil, 'process_iter', lambda attrs: [Process()])
    with pytest.raises(RuntimeError, match='Active worker'):
        manager.assert_no_workers(plan)


def test_completed_evaluation_revalidates_objective_ids_and_scores(monkeypatch, tmp_path):
    from scripts.run_sft_baseline import aggregate_scores
    write(tmp_path / 'plan.json', {'frozen': True})
    samples = {i: {'id': i, 'calls': []} for i in range(128)}
    rows = [{'id': i, 'prediction': '', 'target': [],
             'scores': manager.score_output('', samples[i])} for i in range(128)]
    source, training = {'kind': 'grid_run'}, {'steps': 256}
    monkeypatch.setattr(manager, 'validate_training', lambda *args: (Path('adapter'), source, training))
    directory = tmp_path / 'evaluations' / '32-fixed_025'
    write(directory / 'status.json', {'status': 'complete'})
    provenance = {'plan_sha256': manager.digest(tmp_path / 'plan.json'), 'init': '32',
                  'branch': 'fixed_025', 'source': source,
                  'objective': 'fixed_mixed_kl', 'forward_weight': 0.25}
    metrics = {'count': 128, 'metrics': aggregate_scores(rows), 'training': training,
               'objective': 'fixed_mixed_kl', 'forward_weight': 0.25}
    write(directory / 'provenance.json', provenance)
    write(directory / 'predictions.json', rows)
    write(directory / 'metrics.json', metrics)
    assert manager.validate_evaluation(tmp_path, {}, '32', 'fixed_025', samples) == rows
    metrics['forward_weight'] = 0.5
    write(directory / 'metrics.json', metrics)
    with pytest.raises(ValueError, match='objective mismatch'):
        manager.validate_evaluation(tmp_path, {}, '32', 'fixed_025', samples)
    metrics['forward_weight'] = 0.25
    write(directory / 'metrics.json', metrics)
    rows[0]['scores']['joint_match'] = False
    write(directory / 'predictions.json', rows)
    with pytest.raises(ValueError, match='targets or scores mismatch'):
        manager.validate_evaluation(tmp_path, {}, '32', 'fixed_025', samples)


def test_failed_arm_does_not_block_next_arm_and_final_is_incomplete(monkeypatch, tmp_path):
    order = [('32', 'fixed_050'), ('256', 'fixed_050')]
    monkeypatch.setattr(manager, 'ORDER', order)
    write(tmp_path / 'plan.json', {'config': {}})
    monkeypatch.setattr(manager, 'validate_plan', lambda *args: {})
    monkeypatch.setattr(manager, 'assert_no_workers', lambda *args: None)
    monkeypatch.setattr(manager, 'cache_preflight', lambda *args: None)
    monkeypatch.setattr(manager, 'samples_and_baselines', lambda *args: ({'32': {}, '256': {}}, {}))
    def contract(root, plan, init, branch):
        path = root / 'arms' / f'{init}-{branch}'
        path.mkdir(parents=True, exist_ok=True)
        return path
    monkeypatch.setattr(manager, 'arm_contract', contract)
    calls = []
    def run_stage(root, plan, init, branch, kind, validate):
        calls.append((init, kind))
        return init != '32'
    monkeypatch.setattr(manager, 'run_stage', run_stage)
    monkeypatch.setattr(manager, 'validate_evaluation', lambda *args: ['verified'])
    summaries = []
    def summary(root, samples, baselines, completed, states, *, final=False):
        summaries.append((dict(states), final))
        return len(completed) == len(order)
    monkeypatch.setattr(manager, 'write_summary', summary)
    assert manager.execute(tmp_path) == 1
    assert calls == [('32', 'train'), ('256', 'train'), ('256', 'evaluate')]
    assert manager.read(tmp_path / 'arms/32-fixed_050/status.json')['status'] == 'failed'
    assert manager.read(tmp_path / 'arms/256-fixed_050/status.json')['status'] == 'complete'
    assert manager.read(tmp_path / 'manager-status.json')['status'] == 'incomplete'
    assert summaries[-1][1] is True and not (tmp_path / 'manager.lock').exists()
