"""Prepare and execute the preregistered six-arm comparison in a new directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.baseline_data import score_output
from src.json_io import write_json_atomic as write_json
from scripts.run_init_grid import read
from scripts.run_opd_pilot import sha256
from scripts.run_sft_baseline import aggregate_scores, git_state, paired_joint_counts

ROOT = Path(r'D:\opdistill\experiments\2026-12-28-kl-mechanism\trial')
OLD = Path(r'D:\opdistill\experiments\2026-12-27-init-divergence-grid\plan-ready.json')
OLD_SHA256 = '77431b9b8fc77f708bb0897faa5fa0d6b81b3a1bc3446cb23802cf9b9c9631bd'
ORDER = [('32','gap'), ('32','uniform'), ('256','gap'), ('256','uniform'), ('32','js'), ('256','js')]
BASELINES = ('starting', 'forward_kl', 'reverse_kl')


def prepare():
    state=git_state()
    if state.get('dirty') is not False: raise ValueError('A clean committed worktree is required')
    if ROOT.exists(): raise ValueError('Trial directory already exists')
    if sha256(OLD)!=OLD_SHA256: raise ValueError('Original plan hash mismatch')
    old=read(OLD)
    frozen={}
    for init in ('32','256'):
        for branch in BASELINES:
            directory=Path(old['eval_root'])/f'{init}-{branch}'
            if read(directory/'status.json')['status']!='complete': raise ValueError('Baseline incomplete')
            for name in ('status.json','provenance.json','predictions.json','metrics.json'):
                path=directory/name; frozen[str(path)]=sha256(path)
    plan={**old,'commit':state['commit'],'worktree':str(Path.cwd().resolve()),
          'runs_root':str(ROOT/'runs'),'eval_root':str(ROOT/'evaluations'),
          'old_plan_path':str(OLD),'old_plan_sha256':sha256(OLD),'baseline_sha256':frozen,
          'trial':{'order':ORDER,'routes':['gap','uniform','js'],'selection_fraction':0.25,
                   'uniform_weight':'actual k/T','seed':42,'split':'validation',
                   'stop':'finish active child then stop before next child'}}
    ROOT.mkdir(parents=True)
    write_json(ROOT/'plan.json',plan)
    write_json(ROOT/'manager-status.json',{'status':'prepared'})


def validate_plan(plan):
    if sha256(OLD)!=OLD_SHA256 or plan['old_plan_sha256']!=OLD_SHA256 or Path(plan['old_plan_path'])!=OLD: raise ValueError('Old plan changed')
    old=read(OLD)
    keys=('config','cohort_path','cohort_sha256','data_path','dataset_sha256','inits',
          'teacher_run','teacher_adapter_sha256','reuse_path','reuse_sha256')
    if any(plan[k]!=old[k] for k in keys): raise ValueError('Trial differs from original inputs')
    if plan['trial']['order']!=[list(x) for x in ORDER] or Path(plan['runs_root'])!=ROOT/'runs' or Path(plan['eval_root'])!=ROOT/'evaluations':
        raise ValueError('Trial order or output root mismatch')
    expected_paths={str(Path(old['eval_root'])/f'{init}-{branch}'/name)
                    for init in ('32','256') for branch in BASELINES
                    for name in ('status.json','provenance.json','predictions.json','metrics.json')}
    if set(plan['baseline_sha256'])!=expected_paths: raise ValueError('Baseline manifest incomplete')
    for path,digest in plan['baseline_sha256'].items():
        if sha256(Path(path))!=digest: raise ValueError('Baseline changed')


def run_child(args, label):
    if (ROOT/'STOP').exists(): return False
    write_json(ROOT/'manager-status.json',{'status':'running','stage':label})
    with (ROOT/f'{label}.stdout.log').open('xb') as out, (ROOT/f'{label}.stderr.log').open('xb') as err:
        process=subprocess.Popen(args,stdout=out,stderr=err,cwd=Path.cwd())
        code=process.wait()
    if code: raise RuntimeError(f'{label} exited {code}')
    return True


def summary(plan, stage):
    from scripts.run_init_grid import resolve_adapter as resolve_old
    from scripts.run_kl_mechanism import load_inputs, resolve_adapter as resolve_new
    results={}
    for init in ('32','256'):
        _,_,_,_,evaluation,_=load_inputs(ROOT/'plan.json',init)
        samples={sample['id']:sample for sample,_ in evaluation}
        ids=list(samples)
        arms={}
        present=[]
        for branch in (*BASELINES,'gap','uniform','js'):
            old=branch in BASELINES
            directory=(Path(read(OLD)['eval_root']) if old else ROOT/'evaluations')/f'{init}-{branch}'
            if not old and not (directory/'status.json').exists(): continue
            if read(directory/'status.json')['status']!='complete': raise ValueError('Incomplete evaluation')
            prov=read(directory/'provenance.json')
            expected=plan['old_plan_sha256'] if old else sha256(ROOT/'plan.json')
            if prov['plan_sha256']!=expected or prov['init']!=init or prov['branch']!=branch: raise ValueError('Evaluation provenance mismatch')
            _, source, training = (resolve_old(OLD,read(OLD),init,branch) if old
                                   else resolve_new(ROOT/'plan.json',plan,init,branch))
            if prov['source'] != source: raise ValueError('Evaluation adapter mismatch')
            predictions=read(directory/'predictions.json'); metrics=read(directory/'metrics.json')
            if [r['id'] for r in predictions]!=ids or any(r['target']!=samples[r['id']]['calls'] or r['scores']!=score_output(r['prediction'],samples[r['id']]) for r in predictions):
                raise ValueError('Evaluation cohort or scores mismatch')
            if metrics['count']!=128 or metrics['metrics']!=aggregate_scores(predictions) or metrics['training']!=training: raise ValueError('Metrics mismatch')
            arms[branch]=predictions
            if not old: present.append(branch)
        results[init]={}
        for branch in present:
            comparisons={}
            for base in (*BASELINES,*present):
                if base==branch: continue
                counts=paired_joint_counts(arms[base],arms[branch])
                counts['items']=[{'id':a['id'],'before':a['scores']['joint_match'],
                                  'after':b['scores']['joint_match']}
                                 for a,b in zip(arms[base],arms[branch])]
                comparisons[base]=counts
            results[init][branch]={'metrics':aggregate_scores(arms[branch]),'paired':comparisons}
    if stage == 'final' and any(set(results[i]) != {'gap','uniform','js'} for i in ('32','256')):
        raise ValueError('Final summary requires all arms')
    if stage != 'final':
        init,branch=stage.split('-',1)
        if branch not in results[init]: raise ValueError('Stage arm is missing')
    out=ROOT/'summary'/stage
    if out.exists(): raise ValueError('Summary stage already exists')
    out.mkdir(parents=True)
    write_json(out/'summary.json',{'plan_sha256':sha256(ROOT/'plan.json'),'results':results})
    lines=['# 初始化与 KL 路由试验', '', '本记录为固定种子、验证集配对比较，不能单独推断因果机制或泛化效果。',
           '各臂使用各自学生生成轨迹；每条轨迹中的三种规则按该轨迹的 k 匹配预算，跨臂 k 未必相等。', '']
    for init,branches in results.items():
        lines.extend([f'## 初始化 {init}', ''])
        for branch,result in branches.items():
            m=result['metrics']['joint_match']
            lines.append(f"- {branch}：严格匹配 {m['correct']}/{m['denominator']}。")
            for base,c in result['paired'].items():
                lines.append(f"  - 相对 {base}：由错变对 {c['improved']}，由对变错 {c['regressed']}，其余 {c['unchanged']}。")
        lines.append('')
    lines.append('逐题对比和完整指标见 summary.json；训练过程、梯度、资源和路由明细见各臂原始记录。')
    (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(out/'status.json',{'status':'complete'})


def execute():
    plan=read(ROOT/'plan.json'); validate_plan(plan)
    state=git_state()
    if state.get('dirty') is not False or state.get('commit')!=plan['commit'] or Path.cwd().resolve()!=Path(plan['worktree']).resolve():
        raise ValueError('Trial requires its clean pinned worktree')
    lock=ROOT/'manager.lock'
    fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        with os.fdopen(fd,'w') as f: f.write(str(os.getpid()))
        py=sys.executable; planpath=str(ROOT/'plan.json')
        if not run_child([py,'-m','scripts.run_kl_mechanism','--mode','preflight','--plan',planpath,'--output',str(ROOT/'preflight')], 'preflight'): return
        for init,branch in ORDER:
            train=ROOT/'runs'/f'{init}-{branch}'; evaluation=ROOT/'evaluations'/f'{init}-{branch}'
            command=[py,'-m','scripts.run_with_monitor','--run',str(train),'--','scripts.run_kl_mechanism',
                     '--mode','train','--plan',planpath,'--init',init,'--branch',branch,'--output',str(train)]
            if not run_child(command,f'train-{init}-{branch}'): return
            command=[py,'-m','scripts.run_kl_mechanism','--mode','evaluate','--plan',planpath,'--init',init,'--branch',branch,'--output',str(evaluation)]
            if not run_child(command,f'eval-{init}-{branch}'): return
            validate_plan(plan); summary(plan,f'{init}-{branch}')
        validate_plan(plan); summary(plan,'final')
        write_json(ROOT/'manager-status.json',{'status':'complete'})
    except BaseException as exc:
        write_json(ROOT/'manager-status.json',{'status':'failed','error':f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        if (ROOT/'STOP').exists(): write_json(ROOT/'manager-status.json',{'status':'stopped'})
        lock.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','execute'))
    args=parser.parse_args()
    if args.action=='prepare': prepare()
    else: execute()


if __name__=='__main__': main()
