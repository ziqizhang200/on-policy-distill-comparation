"""Train or evaluate one fixed-cohort initialization-grid arm.

Training must be launched through scripts.run_with_monitor. The JSON plan and
cohort are immutable inputs; outputs are created only in empty directories.
"""
import argparse
import importlib.metadata
import json
import math
import platform
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoTokenizer, set_seed

from src.baseline_data import prepare_splits, read_rows, score_output
from src.init_grid import validate_fixed_cohort, validate_grid_config
from src.kl_mechanism import fixed_mixed_kl, routed_kl

ROUTED_BRANCHES = ('gap', 'uniform', 'js')
FIXED_KL_WEIGHTS = {'fixed_010': 0.10, 'fixed_025': 0.25, 'fixed_050': 0.50,
                    'fixed_075': 0.75, 'fixed_090': 0.90}
BRANCHES = (*ROUTED_BRANCHES, *FIXED_KL_WEIGHTS)
INITIALIZATIONS = ('32', '64', '128', '256')
from src.json_io import write_json_atomic as write_json
from src.opd import sampled_action_loss, student_teacher_divergence
from scripts.run_opd_pilot import (check_tokenizers, hash_tree, load_base, load_student, prompt_ids,
                                   release, sha256, smoke_prefix, validate_teacher_run)
from scripts.run_sft_baseline import (aggregate_scores, encode_sample, evaluate_generation,
                                      git_state, paired_joint_counts, tensor_batch)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fixed_weight_for_plan(plan, init, branch):
    """Authorize fixed arms only when the frozen plan explicitly contains them."""
    if branch not in FIXED_KL_WEIGHTS:
        return None
    trial = plan.get('trial', {})
    if (not isinstance(trial, dict) or trial.get('fixed_weights') != FIXED_KL_WEIGHTS
            or not isinstance(trial.get('order'), list) or [init, branch] not in trial['order']):
        raise ValueError('Fixed KL arm is not authorized by the frozen plan')
    return FIXED_KL_WEIGHTS[branch]


def validate_fixed_run(plan, init, branch, config, provenance, metrics, trajectories):
    """Check fixed-weight metadata and every recorded response position."""
    weight = fixed_weight_for_plan(plan, init, branch)
    if weight is None:
        raise ValueError('Not a fixed KL arm')
    expected_config = {**plan['config'], 'init': init, 'branch': branch,
                       'objective': 'fixed_mixed_kl', 'forward_weight': weight}
    if config != expected_config:
        raise ValueError('Fixed KL configuration mismatch')
    for record in (provenance, metrics):
        if record.get('objective') != 'fixed_mixed_kl' or record.get('forward_weight') != weight:
            raise ValueError('Fixed KL metadata mismatch')
    total = 0
    for row in trajectories:
        prompt = row.get('prompt_token_ids')
        actions = row.get('action_token_ids')
        positions = row.get('logit_positions')
        if (not isinstance(prompt, list) or not prompt or not isinstance(actions, list) or not actions
                or positions != list(range(len(prompt) - 1, len(prompt) + len(actions) - 1))
                or any(not isinstance(row.get(field), list) or len(row[field]) != len(actions)
                       for field in ('student_action_log_probs', 'teacher_action_log_probs'))
                or 'routing' in row
                or row.get('objective') != {'type': 'fixed_mixed_kl',
                                            'forward_weight': weight, 'positions': len(actions)}):
            raise ValueError('Fixed KL trajectory mismatch')
        total += len(actions)
    if (metrics.get('steps') != len(trajectories) or metrics.get('target_tokens') != total
            or metrics.get('optimizer') != 'AdamW'
            or metrics.get('learning_rate') != plan['config']['learning_rate']):
        raise ValueError('Fixed KL training metrics mismatch')


def load_inputs(plan_path, init):
    """Verify all source artifacts and build ordered cohort; no model weights loaded."""
    plan_path = Path(plan_path)
    plan = read(plan_path)
    cfg = plan['config']
    validate_grid_config(cfg)
    state = git_state()
    if state.get('dirty') is not False or state.get('commit') != plan['commit'] or Path.cwd().resolve() != Path(plan['worktree']).resolve():
        raise ValueError('Grid must run from its pinned clean worktree')
    if init not in INITIALIZATIONS:
        raise ValueError('Unknown initialization')
    cohort_path = Path(plan['cohort_path'])
    if sha256(cohort_path) != plan['cohort_sha256']:
        raise ValueError('Cohort hash mismatch')
    cohort = read(cohort_path)
    data = Path(plan['data_path'])
    if sha256(data) != plan['dataset_sha256'] or sha256(data) != cohort['dataset_sha256']:
        raise ValueError('Dataset hash mismatch')
    for path, digest in cohort['evidence_sha256'].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f'Cohort evidence changed: {path}')
    teacher = Path(plan['teacher_run'])
    if hash_tree(teacher / 'adapter') != plan['teacher_adapter_sha256']:
        raise ValueError('Teacher adapter mismatch')
    teacher_gate = validate_teacher_run(teacher, cfg, plan['dataset_sha256'])
    student_manifests = []
    for size in INITIALIZATIONS:
        item = plan['inits'][size]
        evidence = item.get('evidence', item)
        baseline = Path(item['baseline'])
        if read(baseline / 'status.json')['status'] != 'complete':
            raise ValueError(f'Incomplete initialization {size}')
        if sha256(baseline / 'split_manifest.json') != evidence['baseline_manifest_sha256']:
            raise ValueError(f'Initialization manifest mismatch: {size}')
        if sha256(baseline/'config.json') != evidence['config_sha256'] or sha256(baseline/'provenance.json') != evidence['provenance_sha256']:
            raise ValueError(f'Initialization provenance mismatch: {size}')
        if hash_tree(Path(item['adapter'])) != evidence['adapter_files_sha256'] or hash_tree(baseline / 'adapter') != evidence['adapter_files_sha256']:
            raise ValueError(f'Initialization adapter mismatch: {size}')
        bc = read(baseline / 'config.json')
        if (bc['model_id'], bc['model_revision'], bc['dataset_revision'], bc['seed'], bc['validation_fraction'], bc['test_fraction']) != (cfg['student_id'], cfg['student_revision'], cfg['dataset_revision'], cohort['split_seed'], cohort['validation_fraction'], cohort['test_fraction']):
            raise ValueError(f'Initialization configuration mismatch: {size}')
        if bc['max_steps'] * bc['gradient_accumulation_steps'] != int(size):
            raise ValueError(f'Initialization budget mismatch: {size}')
        if read(baseline / 'provenance.json')['dataset_sha256'] != plan['dataset_sha256']:
            raise ValueError(f'Initialization dataset mismatch: {size}')
        student_manifests.append(read(baseline / 'split_manifest.json'))
    teacher_manifest = read(teacher / 'split_manifest.json')
    splits, _ = prepare_splits(read_rows(data), seed=cohort['split_seed'],
        validation_fraction=cohort['validation_fraction'], test_fraction=cohort['test_fraction'])
    train_map = {s['id']: s for s in splits['train']}
    eval_map = {s['id']: s for s in splits['validation']}
    excluded_train, excluded_eval = set(), set(cohort['validation_exclusion_ids'])
    for manifest in [*student_manifests, teacher_manifest]:
        excluded_train.update(manifest['tokenization']['train']['kept_ids'])
        excluded_eval.update(manifest['tokenization']['validation']['kept_ids'])
    validate_fixed_cohort(cohort['train_ids'], cohort['eval_ids'], set(train_map), set(eval_map), excluded_train, excluded_eval)
    student_tok = AutoTokenizer.from_pretrained(cfg['student_id'], revision=cfg['student_revision'], local_files_only=True)
    teacher_tok = AutoTokenizer.from_pretrained(cfg['teacher_id'], revision=cfg['teacher_revision'], local_files_only=True)
    check_tokenizers(student_tok, teacher_tok)
    train = []
    for sid in cohort['train_ids']:
        sample = train_map[sid]
        encoded = encode_sample(student_tok, sample, cfg['max_length'])
        if encoded is None or len(prompt_ids(student_tok, sample)) > cfg['max_prompt_tokens']:
            raise ValueError('Training sample fails fixed length criteria')
        train.append((sample, encoded))
    evaluation = [(eval_map[sid], None) for sid in cohort['eval_ids']]
    for sample, _ in evaluation:
        prompt = prompt_ids(student_tok, sample)
        if len(prompt) > cfg['max_prompt_tokens'] or prompt != prompt_ids(teacher_tok, sample):
            raise ValueError('Validation prompt mismatch or too long')
    return plan, cfg, student_tok, train, evaluation, teacher_gate


def train_arm(plan_path, init, branch, output):
    if branch not in BRANCHES:
        raise ValueError('Unknown branch')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output must be empty')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 required')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'status.json', {'status': 'incomplete'})
    try:
        plan, cfg, tok, training, _, gate = load_inputs(plan_path, init)
        fixed_weight = fixed_weight_for_plan(plan, init, branch)
        if output.resolve() != (Path(plan['runs_root'])/f'{init}-{branch}').resolve():
            raise ValueError('Training output differs from fixed plan')
        adapter = Path(plan['inits'][init]['adapter'])
        objective_metadata = ({'objective': 'fixed_mixed_kl', 'forward_weight': fixed_weight}
                              if fixed_weight is not None else {})
        write_json(output / 'provenance.json', {'plan_sha256': sha256(Path(plan_path)), 'cohort_sha256': plan['cohort_sha256'],
            'initial_adapter_sha256': hash_tree(adapter), 'teacher_gate': gate, 'git': git_state(), 'init': init,
            'branch': branch, 'python': sys.version, 'platform': platform.platform(), 'gpu': torch.cuda.get_device_name(0),
            'cuda': torch.version.cuda, 'packages': {p: importlib.metadata.version(p) for p in ('torch','transformers','peft','bitsandbytes','accelerate')},
            **objective_metadata})
        write_json(output / 'config.json', {**cfg, 'init': init, 'branch': branch, **objective_metadata})
        model = load_student(cfg, adapter, True)
        teacher = None
        if branch != 'continued_sft':
            base = prepare_model_for_kbit_training(load_base(cfg['teacher_id'], cfg['teacher_revision']), use_gradient_checkpointing=False)
            teacher = PeftModel.from_pretrained(base, Path(plan['teacher_run']) / 'adapter', is_trainable=False)
            del base
            teacher.eval(); teacher.requires_grad_(False)
        set_seed(42)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg['learning_rate'])
        device = torch.device('cuda:0'); rows=[]; tokens=0
        branch_dir=output/'training'; branch_dir.mkdir()
        torch.cuda.reset_peak_memory_stats(); start=time.monotonic()
        write_json(branch_dir/'trajectories.json', rows)
        for step,(sample,encoded) in enumerate(training,1):
            optimizer.zero_grad(set_to_none=True)
            if branch == 'continued_sft':
                loss=model(**tensor_batch(encoded,device)).loss
                count=sum(x != -100 for x in encoded['labels'][1:]); row={'step':step,'id':sample['id'],'supervised_tokens':count}
            else:
                prompt=prompt_ids(tok,sample); inputs=torch.tensor([prompt],dtype=torch.long,device=device)
                model.config.use_cache=True
                with torch.no_grad():
                    sequence=model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),do_sample=True,temperature=1.0,top_k=0,top_p=1.0,max_new_tokens=cfg['rollout_max_new_tokens'],pad_token_id=tok.eos_token_id)
                model.config.use_cache=False
                actions=sequence[0,len(prompt):]; count=len(actions)
                if not count: raise ValueError('Empty rollout')
                smoke=None
                if step==1: smoke={'student':smoke_prefix(model,sequence,len(prompt),count),'teacher':smoke_prefix(teacher,sequence,len(prompt),count)}
                positions=torch.arange(len(prompt)-1,len(prompt)+count-1,device=device)
                with torch.no_grad(): teacher_logits=teacher(input_ids=sequence,use_cache=False,logits_to_keep=positions).logits[0]
                student_logits=model(input_ids=sequence,use_cache=False,logits_to_keep=positions).logits[0]
                text=tok.decode(actions,skip_special_tokens=True); scores=score_output(text,sample)
                if fixed_weight is None:
                    loss,diag=routed_kl(student_logits,teacher_logits,route=branch)
                else:
                    loss,diag=fixed_mixed_kl(student_logits,teacher_logits,forward_weight=fixed_weight)
                slp=torch.log_softmax(student_logits.detach().float(),-1).gather(1,actions[:,None]).squeeze(1)
                tlp=torch.log_softmax(teacher_logits.float(),-1).gather(1,actions[:,None]).squeeze(1)
                eos=actions[-1].item()==tok.eos_token_id
                row={'step':step,'id':sample['id'],'prompt_token_ids':prompt,'action_token_ids':actions.tolist(),
                    'logit_positions':positions.tolist(),'student_action_log_probs':slp.tolist(),'teacher_action_log_probs':tlp.tolist(),
                    'rollout_text':text,'parser_scores':scores,'reached_eos':eos,
                    'token_limit_reached':count==cfg['rollout_max_new_tokens'] and not eos,'smoke':smoke,
                    ('routing' if fixed_weight is None else 'objective'):diag}
            tokens+=count
            if not torch.isfinite(loss): raise ValueError('Non-finite loss')
            loss.backward()
            grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not grads or any(not torch.isfinite(g).all() for g in grads): raise ValueError('Invalid gradients')
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            if not math.isfinite(norm.item()) or (norm.item()==0 and branch!='sampled_reverse_kl'): raise ValueError('Invalid gradient norm')
            if teacher is not None and any(p.grad is not None or p.requires_grad for p in teacher.parameters()): raise ValueError('Teacher not frozen')
            optimizer.step(); row.update(loss=loss.item(),gradient_norm=norm.item(),elapsed_seconds=time.monotonic()-start)
            rows.append(row); write_json(branch_dir/'trajectories.json',rows); write_json(output/'train_history.json',rows)
            write_json(output/'progress.json',{'status':'incomplete','stage':'training','branch':'training','step':step,'loss':row['loss'],'gradient_norm':row['gradient_norm'],'elapsed_seconds':row['elapsed_seconds'],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
            if branch!='continued_sft': del student_logits,teacher_logits,slp,tlp,sequence,actions
        model.save_pretrained(output/'adapter')
        write_json(output/'training_metrics.json',{'steps':len(rows),'target_tokens':tokens,'elapsed_seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'optimizer':'AdamW','learning_rate':cfg['learning_rate'],**objective_metadata})
        write_json(output/'artifacts.json',{'adapter_files_sha256':hash_tree(output/'adapter'),
            'training_metrics_sha256':sha256(output/'training_metrics.json'),'trajectories_sha256':sha256(branch_dir/'trajectories.json')})
        write_json(output/'progress.json',{'status':'complete','stage':'complete','completed':len(rows),'total':256})
        write_json(output/'status.json',{'status':'complete'})
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'
        write_json(output/'status.json',{'status':'failed','error':error})
        write_json(output/'progress.json',{'status':'failed','stage':'failed','error':error})
        raise


def resolve_adapter(plan_path, plan, init, branch):
    """Resolve only a verified grid arm or one of the explicitly pinned old arms."""
    if branch == 'starting':
        item = plan['inits'][init]
        return Path(item['adapter']), {'kind':'starting','adapter_files_sha256':item.get('evidence',item)['adapter_files_sha256']}, None
    if branch not in BRANCHES: raise ValueError('Unknown evaluation arm')
    fixed_weight = fixed_weight_for_plan(plan, init, branch)
    old = read(Path(plan['reuse_path']))
    if sha256(Path(plan['reuse_path'])) != plan['reuse_sha256']: raise ValueError('Reuse record changed')
    key = f'{init}:sampled_reverse_kl'
    if key in old['reused'] and branch in ('sampled_reverse_kl','continued_sft'):
        run = Path(old['prior_runs'][key]); item = old['reused'][key][branch]
        sub = 'opd' if branch == 'sampled_reverse_kl' else 'continued_sft'
        if read(run/'status.json')['status'] != 'complete': raise ValueError('Prior run incomplete')
        cfg = read(run/'config.json'); expected = plan['config']
        for field in ('student_id','student_revision','teacher_id','teacher_revision','dataset_source','dataset_revision',
                      'seed','validation_fraction','test_fraction','max_length','max_prompt_tokens','rollout_max_new_tokens',
                      'max_new_tokens','learning_rate','quantization','trial_seed'):
            if cfg[field] != expected[field]: raise ValueError(f'Prior configuration mismatch: {field}')
        if cfg['max_steps'] != 256 or cfg.get('match_supervised_tokens',False) or cfg['divergence'] != 'sampled_reverse_kl':
            raise ValueError('Prior training contract mismatch')
        if read(run/'selection.json')['train_ids'] != read(Path(plan['cohort_path']))['train_ids']:
            raise ValueError('Prior training IDs differ')
        prov=read(run/'provenance.json')
        if prov['dataset_sha256'] != plan['dataset_sha256'] or prov['adapter_files_sha256'] != plan['inits'][init].get('evidence',plan['inits'][init])['adapter_files_sha256'] or prov['teacher_adapter_files_sha256'] != plan['teacher_adapter_sha256']:
            raise ValueError('Prior provenance mismatch')
        adapter=Path(item['adapter']); metrics_path=run/sub/'training_metrics.json'; trajectories_path=run/sub/'trajectories.json'
        if sha256(metrics_path)!=item['training_metrics_sha256'] or sha256(trajectories_path)!=item['trajectories_sha256'] or hash_tree(adapter)!=item['adapter_files_sha256']:
            raise ValueError('Prior artifact mismatch')
        metrics=read(metrics_path); trajectories=read(trajectories_path)
        if metrics['steps']!=256 or [r['id'] for r in trajectories] != read(Path(plan['cohort_path']))['train_ids'] or [r['step'] for r in trajectories]!=list(range(1,257)) or any(not math.isfinite(r['loss']) for r in trajectories):
            raise ValueError('Prior trajectory mismatch')
        return adapter, {'kind':'prior_run','run':str(run),'adapter_files_sha256':item['adapter_files_sha256'],'training_metrics_sha256':sha256(metrics_path),'trajectories_sha256':sha256(trajectories_path)}, metrics
    run=Path(plan['runs_root'])/f'{init}-{branch}'
    if read(run/'status.json')['status']!='complete': raise ValueError('Training run incomplete')
    provenance=read(run/'provenance.json'); config=read(run/'config.json')
    if provenance['plan_sha256']!=sha256(Path(plan_path)) or provenance['init']!=init or provenance['branch']!=branch or config['branch']!=branch:
        raise ValueError('Training provenance mismatch')
    metrics=read(run/'training_metrics.json'); trajectories=read(run/'training'/'trajectories.json')
    if metrics['steps']!=256 or [r['id'] for r in trajectories]!=read(Path(plan['cohort_path']))['train_ids'] or [r['step'] for r in trajectories]!=list(range(1,257)) or any(not math.isfinite(r['loss']) for r in trajectories):
        raise ValueError('Training trajectory mismatch')
    if fixed_weight is not None:
        validate_fixed_run(plan, init, branch, config, provenance, metrics, trajectories)
    adapter=run/'adapter'
    artifacts=read(run/'artifacts.json')
    if artifacts != {'adapter_files_sha256':hash_tree(adapter),'training_metrics_sha256':sha256(run/'training_metrics.json'),'trajectories_sha256':sha256(run/'training'/'trajectories.json')}:
        raise ValueError('Training artifact mismatch')
    return adapter, {'kind':'grid_run','run':str(run),'adapter_files_sha256':hash_tree(adapter),'training_metrics_sha256':sha256(run/'training_metrics.json'),'trajectories_sha256':sha256(run/'training'/'trajectories.json')}, metrics


def evaluate_arm(plan_path,init,branch,output):
    if output.exists() and any(output.iterdir()): raise ValueError('Output must be empty')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA BF16 required')
    output.mkdir(parents=True,exist_ok=True); write_json(output/'status.json',{'status':'incomplete'})
    try:
        plan,cfg,tok,_,evaluation,_=load_inputs(plan_path,init)
        fixed_weight = fixed_weight_for_plan(plan, init, branch)
        objective_metadata = ({'objective': 'fixed_mixed_kl', 'forward_weight': fixed_weight}
                              if fixed_weight is not None else {})
        if output.resolve() != (Path(plan['eval_root'])/f'{init}-{branch}').resolve():
            raise ValueError('Evaluation output differs from fixed plan')
        adapter,source,training_metrics=resolve_adapter(plan_path,plan,init,branch)
        write_json(output/'provenance.json',{'plan_sha256':sha256(Path(plan_path)),'cohort_sha256':plan['cohort_sha256'],'init':init,'branch':branch,'source':source,'git':git_state(),**objective_metadata})
        model=load_student(cfg,adapter,False); predictions=[]; device=torch.device('cuda:0')
        torch.cuda.reset_peak_memory_stats(); start=time.monotonic()
        for sample in evaluation:
            current=evaluate_generation(model,tok,[sample],cfg,device,output/'current.jsonl')
            predictions.extend(current); write_json(output/'predictions.json',predictions)
            write_json(output/'progress.json',{'status':'incomplete','stage':'evaluation','step':len(predictions),'total':128})
        write_json(output/'metrics.json',{'metrics':aggregate_scores(predictions),'count':len(predictions),'training':training_metrics,**objective_metadata,
            'elapsed_seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
        (output/'current.jsonl').unlink(); write_json(output/'progress.json',{'status':'complete','stage':'complete','completed':len(predictions),'total':128}); write_json(output/'status.json',{'status':'complete'})
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'
        write_json(output/'status.json',{'status':'failed','error':error})
        write_json(output/'progress.json',{'status':'failed','stage':'failed','error':error})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('preflight','train','evaluate'), required=True)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--init', choices=('32','256'))
    parser.add_argument('--branch', choices=BRANCHES)
    parser.add_argument('--output', required=True, type=Path)
    args=parser.parse_args()
    if args.mode == 'preflight':
        if args.output.exists() and any(args.output.iterdir()): raise ValueError('Output must be empty')
        args.output.mkdir(parents=True, exist_ok=True)
        try:
            for init in ('32','256'):
                _,_,_,training,evaluation,_=load_inputs(args.plan,init)
                if len(training)!=256 or len(evaluation)!=128: raise ValueError('Cohort size mismatch')
            write_json(args.output/'status.json', {'status':'complete','plan_sha256':sha256(args.plan)})
        except BaseException as exc:
            write_json(args.output/'status.json', {'status':'failed','error':f'{type(exc).__name__}: {exc}'})
            raise
    elif not args.init or not args.branch: parser.error('--init and --branch required')
    elif args.mode=='train': train_arm(args.plan,args.init,args.branch,args.output)
    else: evaluate_arm(args.plan,args.init,args.branch,args.output)


if __name__=='__main__': main()
