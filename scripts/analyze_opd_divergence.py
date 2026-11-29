"""Replay full-vocabulary divergence gradients on fixed historical prefixes."""

import argparse, datetime, hashlib, importlib.metadata, json, math, platform, subprocess, sys, time
from pathlib import Path
import torch
from src.opd import student_teacher_divergence
from src.json_io import write_json_atomic
KINDS = ('reverse_kl', 'forward_kl', 'js', 'mixed_kl')

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def calculations(s, t):
    lq = s.float().log_softmax(-1)
    lp = t.float().log_softmax(-1)
    q = lq.exp()
    p = lp.exp()
    reverse = (q * (lq - lp)).sum(-1)
    forward = (p * (lp - lq)).sum(-1)
    lm = torch.logaddexp(lp, lq) - math.log(2)
    js = 0.5 * (p * (lp - lm) + q * (lq - lm)).sum(-1)
    gr = q * (lq - lp - reverse[:, None])
    gf = q - p
    a = 0.5 * (lq - lm)
    gj = q * (a - (q * a).sum(-1, keepdim=True))
    return (lp, lq, p, q, {'reverse_kl': reverse, 'forward_kl': forward, 'js': js, 'mixed_kl': 0.5 * (forward + reverse)}, {'reverse_kl': gr, 'forward_kl': gf, 'js': gj, 'mixed_kl': 0.5 * (gf + gr)})

def verify(s, t):
    lp, lq, p, q, loss, grad = calculations(s, t)
    checks = {}
    for kind in KINDS:
        x = s.detach().float().requires_grad_()
        y = t.detach().float().requires_grad_()
        v = student_teacher_divergence(x, y, divergence=kind, forward_weight=0.5)
        g, teacher_grad = torch.autograd.grad(v, (x, y), allow_unused=True)
        torch.testing.assert_close(v, loss[kind].mean(), atol=2e-06, rtol=2e-05)
        torch.testing.assert_close(g * len(s), grad[kind], atol=2e-06, rtol=0.0003)
        assert teacher_grad is None and torch.isfinite(g).all()
        checks[kind] = {'max_gradient_abs_error': (g * len(s) - grad[kind]).abs().max().item(), 'loss_abs_error': abs(v.item() - loss[kind].mean().item())}
    for w, k in ((0.0, 'reverse_kl'), (1.0, 'forward_kl')):
        torch.testing.assert_close(student_teacher_divergence(s, t, divergence='mixed_kl', forward_weight=w), student_teacher_divergence(s, t, divergence=k), atol=1e-07, rtol=1e-06)
    torch.testing.assert_close(grad['forward_kl'], q - p)
    return checks

def group(mask, p, q, grads, sign):
    count = int(mask.sum())
    d = {'count': count, 'teacher_mass': p[mask].sum().item(), 'student_mass': q[mask].sum().item(), 'objectives': {}}
    for k, g in grads.items():
        v = g[mask]
        corrective = v * sign > 0
        zero = v == 0
        d['objectives'][k] = {'signed_gradient_sum': v.sum().item(), 'mean_absolute_gradient': v.abs().mean().item() if count else None, 'corrective_count': int(corrective.sum()), 'zero_count': int(zero.sum()), 'corrective_fraction': corrective.float().mean().item() if count else None}
    return d

def summarize(items):
    result = {'position_count': len(items), 'groups': {}, 'objectives': {}}
    for k in KINDS:
        result['objectives'][k] = {'loss_position_mean': sum((x['objectives'][k]['loss'] for x in items)) / len(items), 'gradient_l2_position_mean': sum((x['objectives'][k]['gradient_l2'] for x in items)) / len(items)}
    for name in ('A', 'B'):
        gs = [x['groups'][name] for x in items]
        n = sum((g['count'] for g in gs))
        out = {'positions_nonempty': sum((g['count'] > 0 for g in gs)), 'token_occurrences': n, 'teacher_mass_position_mean': sum((g['teacher_mass'] for g in gs)) / len(gs), 'student_mass_position_mean': sum((g['student_mass'] for g in gs)) / len(gs), 'objectives': {}}
        for k in KINDS:
            v = [g['objectives'][k] for g in gs]
            out['objectives'][k] = {'signed_gradient_sum_per_position': sum((x['signed_gradient_sum'] for x in v)) / len(gs), 'mean_absolute_gradient_per_token': sum((x['mean_absolute_gradient'] * g['count'] for x, g in zip(v, gs) if g['count'])) / n if n else None, 'corrective_fraction_per_token': sum((x['corrective_count'] for x in v)) / n if n else None, 'zero_count': sum((x['zero_count'] for x in v))}
        result['groups'][name] = out
    return result

def main():
    ap = argparse.ArgumentParser()
    for a in ('run', 'teacher-run', 'student-adapter', 'output'):
        ap.add_argument('--' + a, type=Path, required=True)
    ap.add_argument('--date', default=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).date().isoformat(), help='ISO run date in Asia/Shanghai')
    args = ap.parse_args()
    datetime.date.fromisoformat(args.date)
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise ValueError('output must be empty')
    out.mkdir(parents=True, exist_ok=True)
    prefix = f'{args.date}-divergence-fixed-prefix'
    write = lambda n, v: write_json_atomic(out / f'{prefix}-{n}.json', v)
    write('status', {'status': 'incomplete'})
    start = time.monotonic()
    try:
        from peft import PeftModel, prepare_model_for_kbit_training
        from transformers import AutoTokenizer
        from scripts.run_opd_pilot import load_base, hash_tree, check_tokenizers
        from src.teacher_tail import validate_trajectory, check_replay_log_probs
        run = args.run
        teacher = args.teacher_run
        student = args.student_adapter
        source_names = ('config.json', 'provenance.json', 'selection.json', 'status.json', 'opd/trajectories.json')
        source_hashes = {name: sha(run / name) for name in source_names}
        student_hashes = hash_tree(student)
        teacher_hashes = hash_tree(teacher / 'adapter')
        config = read(run / 'config.json')
        prov = read(run / 'provenance.json')
        rows = read(run / 'opd/trajectories.json')
        selection = read(run / 'selection.json')
        if read(run / 'status.json')['status'] != 'complete' or prov['git'].get('dirty') is not False:
            raise ValueError('source run must be complete and have clean Git provenance')
        if len(rows) != 16 or [x['id'] for x in rows] != selection['train_ids']:
            raise ValueError('source must contain 16 trajectories matching ordered training IDs')
        if hash_tree(student) != prov['adapter_files_sha256'] or hash_tree(teacher / 'adapter') != prov['teacher_adapter_files_sha256']:
            raise ValueError('student or teacher adapter hash mismatch')
        if not all((sha(teacher / n) == h for n, h in prov['teacher_evidence_sha256'].items())):
            raise ValueError('teacher run evidence hash mismatch')
        torch.manual_seed(97)
        synthetic = verify(torch.randn(4, 7), torch.randn(4, 7))
        extreme = verify(torch.tensor([[1000.0, -1000.0, 0.0]]), torch.tensor([[-1000.0, 1000.0, 0.0]]))
        write('cpu-verification', {'status': 'passed', 'seed': 97, 'synthetic': synthetic, 'extreme': extreme})
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA with BF16 support required')
        torch.cuda.reset_peak_memory_stats()
        tok = AutoTokenizer.from_pretrained(config['teacher_id'], revision=config['teacher_revision'], local_files_only=True)
        student_tok = AutoTokenizer.from_pretrained(config['student_id'], revision=config['student_revision'], local_files_only=True)
        check_tokenizers(student_tok, tok)
        models = []
        for name, rev, adapter in ((config['teacher_id'], config['teacher_revision'], teacher / 'adapter'), (config['student_id'], config['student_revision'], student)):
            base = prepare_model_for_kbit_training(load_base(name, rev), use_gradient_checkpointing=False)
            m = PeftModel.from_pretrained(base, adapter, is_trainable=False)
            m.eval()
            m.requires_grad_(False)
            models.append(m)
            del base
        tm, sm = models
        results = []
        replay = {}
        realcheck = None
        for row in rows:
            positions = validate_trajectory(row, tok.eos_token_id)
            seq = torch.tensor([row['prompt_token_ids'] + row['action_token_ids']], device='cuda', dtype=torch.long)
            ix = torch.tensor(positions, device='cuda')
            with torch.no_grad():
                t = tm(input_ids=seq, use_cache=False, logits_to_keep=ix).logits[0].float()
                s = sm(input_ids=seq, use_cache=False, logits_to_keep=ix).logits[0].float()
                actions = torch.tensor(row['action_token_ids'], device='cuda')
                actual = t.log_softmax(-1).gather(1, actions[:, None]).squeeze(1).cpu()
                replay[str(row['step'])] = check_replay_log_probs(actual, torch.tensor(row['teacher_action_log_probs']), 0.03)
            if realcheck is None:
                with torch.enable_grad():
                    realcheck = verify(s[:min(3, len(s))], t[:min(3, len(t))])
            for begin in range(0, len(positions), 4):
                with torch.no_grad():
                    lp, lq, p, q, loss, grad = calculations(s[begin:begin + 4], t[begin:begin + 4])
                    top = torch.zeros_like(p, dtype=torch.bool).scatter_(1, lp.topk(32, dim=-1).indices, True)
                    A = top & (lp >= lq + math.log(2))
                    B = (lp <= math.log(0.0001)) & (lq >= math.log(1e-05)) & (lq >= lp + math.log(2))
                    for j in range(len(lp)):
                        i = begin + j
                        gs = {k: v[j] for k, v in grad.items()}
                        item = {'sample_id': row['id'], 'step': row['step'], 'action_index': i, 'logit_position': positions[i], 'token_id': row['action_token_ids'][i], 'is_eos': row['action_token_ids'][i] == tok.eos_token_id, 'groups': {'A': group(A[j], p[j], q[j], gs, -1), 'B': group(B[j], p[j], q[j], gs, 1)}, 'objectives': {k: {'loss': loss[k][j].item(), 'gradient_l2': grad[k][j].norm().item()} for k in KINDS}}
                        results.append(item)
            write('progress', {'status': 'running', 'trajectories_completed': row['step'], 'positions_completed': len(results), 'elapsed_seconds': time.monotonic() - start})
            del t, s, seq
        if len(results) != 689:
            raise ValueError(f'expected 689 saved action positions, got {len(results)}')
        grouped = [summarize([x for x in results if x['step'] == row['step']]) for row in rows]
        examples = {name: {'empty': next(({'step': x['step'], 'action_index': x['action_index']} for x in results if x['groups'][name]['count'] == 0), None), 'noncorrective': {k: next(({'step': x['step'], 'action_index': x['action_index']} for x in results if x['groups'][name]['count'] and x['groups'][name]['objectives'][k]['corrective_count'] < x['groups'][name]['count']), None) for k in KINDS}} for name in ('A', 'B')}
        summary = {'pooled': summarize(results), 'trajectories': [{'step': row['step'], 'sample_id': row['id'], 'summary': g} for row, g in zip(rows, grouped)], 'equal_trajectory': {'objective_loss_mean': {k: sum((g['objectives'][k]['loss_position_mean'] for g in grouped)) / len(grouped) for k in KINDS}, 'objective_gradient_l2_mean': {k: sum((g['objectives'][k]['gradient_l2_position_mean'] for g in grouped)) / len(grouped) for k in KINDS}, 'group_teacher_mass_mean': {k: sum((g['groups'][k]['teacher_mass_position_mean'] for g in grouped)) / len(grouped) for k in ('A', 'B')}, 'group_student_mass_mean': {k: sum((g['groups'][k]['student_mass_position_mean'] for g in grouped)) / len(grouped) for k in ('A', 'B')}}, 'examples_first_in_trajectory_order': examples}
        if ({name: sha(run / name) for name in source_names} != source_hashes
                or hash_tree(student) != student_hashes
                or hash_tree(teacher / 'adapter') != teacher_hashes
                or not all(sha(teacher / name) == digest for name, digest in prov['teacher_evidence_sha256'].items())):
            raise RuntimeError('source run or model evidence changed during replay')
        write('positions', results)
        write('summary', summary)
        write('provenance', {'git_commit': subprocess.check_output(['git', '-c', f'safe.directory={Path(__file__).resolve().parent.parent.as_posix()}', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent.parent, text=True).strip(), 'git_dirty': bool(subprocess.check_output(['git', '-c', f'safe.directory={Path(__file__).resolve().parent.parent.as_posix()}', 'status', '--porcelain', '--untracked-files=all'], cwd=Path(__file__).resolve().parent.parent, text=True).strip()), 'source_git': prov['git'], 'source_hashes': source_hashes, 'script_sha256': sha(Path(__file__)), 'student_adapter_hashes': student_hashes, 'teacher_adapter_hashes': teacher_hashes, 'tokenizer_alignment': 'student and teacher vocabulary, special tokens, EOS and chat template checked equal', 'teacher_evidence_hashes': prov['teacher_evidence_sha256'], 'config': config, 'argv': sys.orig_argv, 'python': sys.version, 'platform': platform.platform(), 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0), 'packages': {n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes')}, 'teacher_replay_max_abs_logp_difference_by_step': replay, 'real_first_three_position_verification': realcheck, 'temperature': 1, 'student': 'fixed starting adapter, not historical per-step student', 'gradient_units': 'individual position loss derivative w.r.t. student logits; not parameter gradient', 'mask_A': 'teacher top-32 and log(p)>=log(q)+log(2)', 'mask_B': 'log(p)<=log(1e-4), log(q)>=log(1e-5), log(q)>=log(p)+log(2)', 'topk_tie_policy': 'torch.topk, arbitrary membership at exact cutoff ties', 'population': '16 previously used historical training trajectories; correlated positions, includes EOS; diagnostic only; no optimization or evaluation gain', 'elapsed_seconds': time.monotonic() - start, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
        write('status', {'status': 'complete', 'trajectories': len(rows), 'positions': len(results)})
    except Exception as e:
        write('status', {'status': 'failed', 'error': f'{type(e).__name__}: {e}'})
        raise
if __name__ == '__main__':
    main()
