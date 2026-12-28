"""Run the fixed-weight KL grid against the existing frozen validation cohort."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

import psutil

from src.baseline_data import score_output
from src.json_io import write_json_atomic as write_json


SOURCE_SHA256 = '77431b9b8fc77f708bb0897faa5fa0d6b81b3a1bc3446cb23802cf9b9c9631bd'
FIXED_WEIGHTS = {'fixed_010': 0.1, 'fixed_025': 0.25, 'fixed_050': 0.5,
                 'fixed_075': 0.75, 'fixed_090': 0.9}
ORDER = [(init, branch) for branch in ('fixed_050', 'fixed_025', 'fixed_075',
                                       'fixed_010', 'fixed_090')
         for init in ('32', '256')]
BASELINES = ('starting', 'continued_sft', 'forward_kl', 'reverse_kl')
SOURCE_KEYS = ('config', 'cohort_path', 'cohort_sha256', 'data_path', 'dataset_sha256',
               'inits', 'teacher_run', 'teacher_adapter_sha256', 'reuse_path', 'reuse_sha256')
CODE_FILES = ('scripts/manage_fixed_kl.py', 'scripts/run_kl_mechanism.py',
              'scripts/run_with_monitor.py', 'src/kl_mechanism.py', 'src/opd.py')
MAX_ATTEMPTS = 2


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def git_state():
    from scripts.run_sft_baseline import git_state as current_state
    return current_state()


def baseline_paths(source):
    base = Path(source['eval_root'])
    return [base / f'{init}-{branch}' / name for init in ('32', '256')
            for branch in BASELINES
            for name in ('status.json', 'provenance.json', 'predictions.json', 'metrics.json')]


def prepare(root, source_plan):
    root, source_plan = Path(root).resolve(), Path(source_plan).resolve()
    if root.exists() or not root.parent.is_dir():
        raise ValueError('Root must be new and its parent must already exist')
    state = git_state()
    if state.get('dirty') is not False or not state.get('commit'):
        raise ValueError('A clean committed worktree is required')
    if digest(source_plan) != SOURCE_SHA256:
        raise ValueError('Source plan hash mismatch')
    source = read(source_plan)
    for init in ('32', '256'):
        for branch in BASELINES:
            if read(Path(source['eval_root']) / f'{init}-{branch}' / 'status.json')['status'] != 'complete':
                raise ValueError('Baseline is incomplete')
    worktree = Path.cwd().resolve()
    plan = {**source, 'commit': state['commit'], 'worktree': str(worktree),
            'runs_root': str(root / 'runs'), 'eval_root': str(root / 'evaluations'),
            'source_plan_path': str(source_plan), 'source_plan_sha256': SOURCE_SHA256,
            'baseline_sha256': {str(p): digest(p) for p in baseline_paths(source)},
            'code_sha256': {p: digest(worktree / p) for p in CODE_FILES},
            'trial': {'fixed_weights': FIXED_WEIGHTS, 'order': [list(x) for x in ORDER],
                      'max_attempts': MAX_ATTEMPTS, 'split': 'validation', 'seed': 42}}
    root.mkdir()
    write_json(root / 'plan.json', plan)
    (root / 'plan.sha256').write_text(digest(root / 'plan.json') + '\n', encoding='ascii')
    status(root, 'prepared', 'prepared')
    return plan


def validate_plan(root, plan):
    root = Path(root).resolve()
    if digest(root / 'plan.json') != (root / 'plan.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Frozen plan changed')
    source_path = Path(plan['source_plan_path'])
    if plan['source_plan_sha256'] != SOURCE_SHA256 or digest(source_path) != SOURCE_SHA256:
        raise ValueError('Source plan changed')
    source = read(source_path)
    if any(plan[k] != source[k] for k in SOURCE_KEYS):
        raise ValueError('Fixed trial input differs from source')
    expected_trial = {'fixed_weights': FIXED_WEIGHTS, 'order': [list(x) for x in ORDER],
                      'max_attempts': MAX_ATTEMPTS, 'split': 'validation', 'seed': 42}
    if plan['trial'] != expected_trial:
        raise ValueError('Fixed trial contract changed')
    if Path(plan['runs_root']).resolve() != root / 'runs' or Path(plan['eval_root']).resolve() != root / 'evaluations':
        raise ValueError('Output roots differ from plan')
    state = git_state()
    worktree = Path(plan['worktree']).resolve()
    if state.get('dirty') is not False or state.get('commit') != plan['commit'] or Path.cwd().resolve() != worktree:
        raise ValueError('Run from the clean pinned worktree')
    if set(plan['code_sha256']) != set(CODE_FILES) or any(digest(worktree / p) != h for p, h in plan['code_sha256'].items()):
        raise ValueError('Pinned code changed')
    if set(plan['baseline_sha256']) != {str(p) for p in baseline_paths(source)}:
        raise ValueError('Baseline manifest is incomplete')
    if any(digest(Path(p)) != h for p, h in plan['baseline_sha256'].items()):
        raise ValueError('Baseline changed')
    return source


def status(root, state, stage, *, arm=None, attempt=None, child_pid=None, progress=None, error=None):
    payload = {'status': state, 'stage': stage, 'updated_at': now(), 'pid': os.getpid(),
               'arm': arm, 'attempt': attempt, 'child_pid': child_pid}
    if progress is not None:
        payload['progress'] = progress
    if error:
        payload['error'] = str(error)
    write_json(Path(root) / 'manager-status.json', payload)


def assert_no_workers(plan_path):
    """Fail closed if a prior launcher or its worker is still using this plan."""
    needle = str(Path(plan_path).resolve()).replace('\\', '/').casefold()
    for process in psutil.process_iter(['pid', 'name']):
        try:
            if process.info['pid'] == os.getpid():
                continue
            name = (process.info.get('name') or '').casefold()
            if not name.startswith('python') or name.startswith('pythonw'):
                continue
            args = process.cmdline()
            command = ' '.join(args).replace('\\', '/').casefold()
            if needle in command and ('scripts.run_kl_mechanism' in command or 'scripts.run_with_monitor' in command):
                raise RuntimeError(f'Active worker or launcher for this plan: {process.info["pid"]}')
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except psutil.AccessDenied as exc:
            raise RuntimeError('Cannot verify active processes safely') from exc


def offline_environment():
    env = os.environ.copy()
    env.update(HF_HOME=r'D:\opdistill\hf-cache', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONDONTWRITEBYTECODE='1')
    return env


def cache_preflight(config):
    """Resolve the exact cached revisions without requesting network access."""
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    for role in ('student', 'teacher'):
        repo, revision = config[f'{role}_id'], config[f'{role}_revision']
        snapshot = Path(snapshot_download(repo, revision=revision, local_files_only=True,
                                          cache_dir=str(Path(r'D:\opdistill\hf-cache') / 'hub')))
        if snapshot.name != revision:
            raise ValueError(f'{role} cache revision mismatch')
        AutoConfig.from_pretrained(snapshot, local_files_only=True)
        AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        index = snapshot / 'model.safetensors.index.json'
        files = set(read(index)['weight_map'].values()) if index.exists() else {'model.safetensors'}
        if not files or any(not (snapshot / name).is_file() for name in files):
            raise ValueError(f'{role} cached model weights incomplete')


def samples_and_baselines(root, plan, source):
    from scripts.run_init_grid import resolve_adapter as resolve_old
    from scripts.run_kl_mechanism import load_inputs
    from scripts.run_sft_baseline import aggregate_scores
    samples, baselines = {}, {}
    for init in ('32', '256'):
        _, _, _, _, evaluation, _ = load_inputs(Path(root) / 'plan.json', init)
        sample_map = {sample['id']: sample for sample, _ in evaluation}
        if len(sample_map) != 128:
            raise ValueError('Validation cohort must contain 128 unique samples')
        samples[init] = sample_map
        baselines[init] = {}
        for branch in BASELINES:
            directory = Path(source['eval_root']) / f'{init}-{branch}'
            prov, rows, metrics = (read(directory / name) for name in
                                   ('provenance.json', 'predictions.json', 'metrics.json'))
            _, expected_source, training = resolve_old(Path(plan['source_plan_path']), source, init, branch)
            if (prov['plan_sha256'], prov['init'], prov['branch'], prov['source']) != (
                    SOURCE_SHA256, init, branch, expected_source):
                raise ValueError('Baseline provenance mismatch')
            verify_rows(rows, metrics, sample_map, aggregate_scores, training)
            baselines[init][branch] = rows
    return samples, baselines


def verify_rows(rows, metrics, samples, aggregate_scores, training):
    if [r['id'] for r in rows] != list(samples):
        raise ValueError('Ordered validation IDs mismatch')
    if any(r['target'] != samples[r['id']]['calls'] or
           r['scores'] != score_output(r['prediction'], samples[r['id']]) for r in rows):
        raise ValueError('Validation targets or scores mismatch')
    if metrics['count'] != 128 or metrics['metrics'] != aggregate_scores(rows) or metrics['training'] != training:
        raise ValueError('Validation metrics mismatch')


def validate_training(root, plan, init, branch):
    from scripts.run_kl_mechanism import resolve_adapter
    return resolve_adapter(Path(root) / 'plan.json', plan, init, branch)


def validate_evaluation(root, plan, init, branch, samples):
    from scripts.run_sft_baseline import aggregate_scores
    directory = Path(root) / 'evaluations' / f'{init}-{branch}'
    if read(directory / 'status.json')['status'] != 'complete':
        raise ValueError('Evaluation incomplete')
    prov, rows, metrics = (read(directory / name) for name in
                           ('provenance.json', 'predictions.json', 'metrics.json'))
    _, source, training = validate_training(root, plan, init, branch)
    weight = FIXED_WEIGHTS[branch]
    if (prov['plan_sha256'], prov['init'], prov['branch'], prov['source'],
            prov['objective'], prov['forward_weight']) != (
            digest(Path(root) / 'plan.json'), init, branch, source, 'fixed_mixed_kl', weight):
        raise ValueError('Evaluation provenance mismatch')
    if metrics['objective'] != 'fixed_mixed_kl' or metrics['forward_weight'] != weight:
        raise ValueError('Evaluation objective mismatch')
    verify_rows(rows, metrics, samples, aggregate_scores, training)
    return rows


def progress_snapshot(output):
    path = Path(output) / 'progress.json'
    try:
        value = read(path)
        value['file_updated_at'] = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec='seconds')
        return value
    except (OSError, ValueError):
        return None


def transient_error(text):
    text = text.casefold()
    return any(marker in text for marker in ('sslerror', 'connectionreseterror', 'connection aborted',
        'connection reset', 'timed out', 'timeouterror', 'temporarily unavailable',
        'winerror 5', 'winerror 32', 'winerror 33', 'http 502', 'http 503', 'http 504'))


def archive_output(root, output, attempt_dir):
    root, output, attempt_dir = Path(root).resolve(), Path(output), Path(attempt_dir).resolve()
    if not output.exists():
        return None
    if output.is_symlink() or not output.resolve().is_relative_to(root) or not attempt_dir.is_relative_to(root):
        raise ValueError('Unsafe archive path')
    destination = attempt_dir / 'failed-output'
    if destination.exists():
        raise ValueError('Failure archive already exists')
    output.rename(destination)
    return str(destination)


def run_process(root, init, branch, kind, attempt, output):
    root, output = Path(root), Path(output)
    plan_path = root / 'plan.json'
    label = f'{init}-{branch}'
    attempt_dir = root / 'attempts' / label / kind / f'{attempt:04d}'
    attempt_dir.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, '-m']
    if kind == 'train':
        command += ['scripts.run_with_monitor', '--run', str(output), '--', 'scripts.run_kl_mechanism']
    else:
        command += ['scripts.run_kl_mechanism']
    command += ['--mode', 'train' if kind == 'train' else 'evaluate', '--plan', str(plan_path),
                '--init', init, '--branch', branch, '--output', str(output)]
    record = {'outcome': 'running', 'kind': kind, 'attempt': attempt, 'command': command,
              'started_at': now(), 'output': str(output)}
    write_json(attempt_dir / 'attempt.json', record)
    with (attempt_dir / 'stdout.log').open('xb') as stdout, (attempt_dir / 'stderr.log').open('xb') as stderr:
        process = subprocess.Popen(command, cwd=Path.cwd(), env=offline_environment(), stdout=stdout, stderr=stderr)
        record['child_pid'] = process.pid
        write_json(attempt_dir / 'attempt.json', record)
        status(root, 'running', kind, arm=label, attempt=attempt, child_pid=process.pid)
        while True:
            try:
                code = process.wait(timeout=15)
                break
            except subprocess.TimeoutExpired:
                status(root, 'running', kind, arm=label, attempt=attempt, child_pid=process.pid,
                       progress=progress_snapshot(output))
    record.update(returncode=code, finished_at=now())
    write_json(attempt_dir / 'attempt.json', record)
    return attempt_dir, record


def run_stage(root, plan, init, branch, kind, validate):
    root = Path(root)
    label = f'{init}-{branch}'
    output = root / ('runs' if kind == 'train' else 'evaluations') / label
    attempt_root = root / 'attempts' / label / kind
    attempt_root.mkdir(parents=True, exist_ok=True)
    attempts = sorted(p for p in attempt_root.iterdir() if p.is_dir() and p.name.isdigit())
    if output.exists() and (output / 'status.json').exists() and read(output / 'status.json').get('status') == 'complete':
        validate()
        if attempts and (attempts[-1] / 'attempt.json').exists():
            record = read(attempts[-1] / 'attempt.json')
            if record.get('outcome') == 'running':
                record.update(outcome='complete', validated_at=now(), recovered=True)
                write_json(attempts[-1] / 'attempt.json', record)
        return True
    if output.exists() and not attempts:
        raise ValueError(f'Untracked output cannot be resumed: {output}')
    if attempts:
        last = attempts[-1]
        record = read(last / 'attempt.json') if (last / 'attempt.json').exists() else {'outcome': 'running'}
        if record.get('outcome') == 'running':
            record.update(outcome='interrupted', classification='transient', finished_at=now())
            write_json(last / 'attempt.json', record)
        if output.exists():
            record['archive'] = archive_output(root, output, last)
            write_json(last / 'attempt.json', record)
        if record.get('classification') != 'transient':
            return False
    while len(attempts) < MAX_ATTEMPTS:
        if (root / 'STOP').exists():
            return None
        number = len(attempts) + 1
        attempt_dir, record = run_process(root, init, branch, kind, number, output)
        attempts.append(attempt_dir)
        try:
            validate()
        except Exception as exc:
            failure = f'{type(exc).__name__}: {exc}'
        else:
            record.update(outcome='complete', validated_at=now())
            write_json(attempt_dir / 'attempt.json', record)
            return True
        stderr = (attempt_dir / 'stderr.log').read_text(encoding='utf-8', errors='replace')
        record.update(outcome='failed', error=failure,
                      classification='transient' if transient_error(stderr + '\n' + failure) else 'persistent')
        write_json(attempt_dir / 'attempt.json', record)
        if output.exists():
            record['archive'] = archive_output(root, output, attempt_dir)
            write_json(attempt_dir / 'attempt.json', record)
        if record['classification'] != 'transient':
            break
    return False


def arm_contract(root, plan, init, branch):
    directory = Path(root) / 'arms' / f'{init}-{branch}'
    directory.mkdir(parents=True, exist_ok=True)
    objective = {'objective': 'fixed_mixed_kl', 'forward_weight': FIXED_WEIGHTS[branch]}
    contract = {'init': init, 'branch': branch, **objective,
                'plan_sha256': digest(Path(root) / 'plan.json'),
                'code_sha256': plan['code_sha256'],
                'train_config': {**plan['config'], 'init': init, 'branch': branch, **objective},
                'evaluation_config': {**plan['config'], 'init': init, 'branch': branch, **objective,
                                      'split': 'validation', 'do_sample': False, 'samples': 128}}
    path = directory / 'contract.json'
    if path.exists():
        if read(path) != contract:
            raise ValueError('Arm contract changed')
    else:
        write_json(path, contract)
    return directory


def write_summary(root, samples, baselines, completed, states, *, final=False):
    from scripts.run_sft_baseline import aggregate_scores, paired_joint_counts
    result = []
    lines = ['# 固定权重 KL 验证集累计结果', '',
             '每臂单种子，指标为 128 题有序函数名与参数严格联合匹配；未执行真实工具。', '',
             '| 起点 | 前向权重 | 状态 | 严格匹配 | 相对起点 | 相对续训 SFT | 相对 FKL | 相对 RKL |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for init, branch in ORDER:
        label = f'{init}-{branch}'
        item = {'init': init, 'branch': branch, 'forward_weight': FIXED_WEIGHTS[branch],
                'status': states.get(label, 'pending')}
        if label in completed:
            rows = completed[label]
            item['metrics'] = aggregate_scores(rows)
            item['paired'] = {base: paired_joint_counts(baselines[init][base], rows) for base in BASELINES}
            score = item['metrics']['joint_match']['correct']
            diffs = [score - aggregate_scores(baselines[init][base])['joint_match']['correct'] for base in BASELINES]
            columns = [f'{score}/128', *(f'{n:+d}' for n in diffs)]
        else:
            columns = ['—'] * 5
        result.append(item)
        lines.append(f"| {init} | {FIXED_WEIGHTS[branch]:.2f} | {item['status']} | " + ' | '.join(columns) + ' |')
    summary_dir = Path(root) / 'summary'
    summary_dir.mkdir(exist_ok=True)
    complete = len(completed) == len(ORDER)
    write_json(summary_dir / 'summary.json', {'updated_at': now(), 'status': 'complete' if complete else ('incomplete' if final else 'running'),
                                              'results': result})
    lines.extend(['', '差值为本臂相对同一起点既有对照的正确题数变化；逐题配对计数保存在 JSON。',
                  '共享验证集、单训练种子和独立在线轨迹限制结论的推广；等步数不代表等计算。'])
    tmp = summary_dir / f'.summary-{os.getpid()}.tmp'
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    for attempt in range(10):
        try:
            os.replace(tmp, summary_dir / 'summary.md')
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1)
    return complete


def execute(root):
    root = Path(root).resolve()
    plan = read(root / 'plan.json')
    lock = root / 'manager.lock'
    fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        with os.fdopen(fd, 'w', encoding='ascii') as handle:
            handle.write(str(os.getpid()))
        source = validate_plan(root, plan)
        assert_no_workers(root / 'plan.json')
        status(root, 'running', 'preflight')
        cache_preflight(plan['config'])
        samples, baselines = samples_and_baselines(root, plan, source)
        completed, states = {}, {}
        for init, branch in ORDER:
            label = f'{init}-{branch}'
            directory = arm_contract(root, plan, init, branch)
            state_file = directory / 'status.json'
            previous = read(state_file) if state_file.exists() else {}
            evaluation = root / 'evaluations' / label
            if evaluation.exists() and (evaluation / 'status.json').exists() and read(evaluation / 'status.json').get('status') == 'complete':
                try:
                    completed[label] = validate_evaluation(root, plan, init, branch, samples[init])
                except (ValueError, KeyError, FileNotFoundError) as exc:
                    states[label] = 'failed'
                    write_json(state_file, {'status': 'failed', 'updated_at': now(), 'error': str(exc)})
                else:
                    states[label] = 'complete'
                    write_json(state_file, {'status': 'complete', 'updated_at': now()})
            elif previous.get('status') == 'failed':
                states[label] = 'failed'
            elif (root / 'STOP').exists():
                states[label] = 'pending'
                write_summary(root, samples, baselines, completed, states, final=True)
                status(root, 'stopped', 'stopped')
                return 0
            else:
                write_json(state_file, {'status': 'running', 'updated_at': now()})
                try:
                    train = run_stage(root, plan, init, branch, 'train',
                                      lambda: validate_training(root, plan, init, branch))
                except (ValueError, KeyError, FileNotFoundError) as exc:
                    states[label] = 'failed'
                    write_json(state_file, {'status': 'failed', 'updated_at': now(), 'error': str(exc)})
                    write_summary(root, samples, baselines, completed, states)
                    continue
                if train is None:
                    status(root, 'stopped', 'stopped')
                    return 0
                if train:
                    evaluate = run_stage(root, plan, init, branch, 'evaluate',
                        lambda: validate_evaluation(root, plan, init, branch, samples[init]))
                    if evaluate is None:
                        status(root, 'stopped', 'stopped')
                        return 0
                else:
                    evaluate = False
                if evaluate:
                    completed[label] = validate_evaluation(root, plan, init, branch, samples[init])
                    states[label] = 'complete'
                else:
                    states[label] = 'failed'
                write_json(state_file, {'status': states[label], 'updated_at': now()})
            write_summary(root, samples, baselines, completed, states)
        complete = write_summary(root, samples, baselines, completed, states, final=True)
        status(root, 'complete' if complete else 'incomplete', 'complete' if complete else 'incomplete')
        return 0 if complete else 1
    except BaseException as exc:
        status(root, 'failed', 'failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'execute'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--source-plan', type=Path)
    args = parser.parse_args(argv)
    if args.action == 'prepare':
        if args.source_plan is None:
            parser.error('prepare requires --source-plan')
        prepare(args.root, args.source_plan)
        return 0
    if args.source_plan is not None:
        parser.error('--source-plan is only valid for prepare')
    return execute(args.root)


if __name__ == '__main__':
    raise SystemExit(main())
