"""Read-only Tk monitor for recorded training runs; never modifies experiment data."""
import argparse
import json
import math
from pathlib import Path
import tkinter as tk
from tkinter import ttk

BRANCHES = ('opd', 'continued_sft')

def read_json(path):
    try:
        with path.open(encoding='utf-8-sig') as f:
            value = json.load(f)
        return value, None
    except (OSError, ValueError, UnicodeError) as exc:
        return None, f'{path.name}: {exc}'

def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

def snapshot(path):
    path = Path(path)
    status, status_error = read_json(path / 'status.json')
    config, _ = read_json(path / 'config.json')
    status = status if isinstance(status, dict) else {}
    config = config if isinstance(config, dict) else {}
    # Manager paths identify the current seed in status.output.
    child = Path(status['output']) if isinstance(status.get('output'), str) else path
    progress, error = read_json(child / 'progress.json')
    progress = progress if isinstance(progress, dict) else {}
    if child != path:
        child_config, _ = read_json(child / 'config.json')
        if isinstance(child_config, dict): config = child_config
    stage = progress.get('stage', '')
    step = progress.get('step')
    total = None
    label = '进度'
    if stage == 'training':
        total = progress.get('total_steps', config.get('max_steps', config.get('max_train_steps')))
        label = '训练步'
    elif 'evaluation' in stage:
        total = progress.get('evaluation_total', progress.get('total', config.get('eval_samples', config.get('max_eval_samples'))))
        step = progress.get('evaluation_completed', progress.get('completed', step))
        label = '评测样本'
    elif stage == 'complete':
        # Some runners retain an ambiguous step, but explicit completed/total is reliable.
        step = progress.get('completed')
        total = progress.get('total')
        if step is not None and total is not None: label = '已完成'
    series = {}
    for branch in BRANCHES:
        records, _ = read_json(child / branch / 'trajectories.json')
        if isinstance(records, list):
            series[branch] = [(r['step'], r['loss']) for r in records if isinstance(r, dict) and numeric(r.get('step')) and numeric(r.get('loss'))]
    history, _ = read_json(child / 'train_history.json')
    if isinstance(history, list):
        series['training'] = [(r['step'], r['loss']) for r in history if isinstance(r, dict) and numeric(r.get('step')) and numeric(r.get('loss'))]
    warnings = []
    if status_error and not progress: warnings.append(status_error)
    if error: warnings.append(error)
    if progress.get('error'): warnings.append(str(progress['error']))
    return {'path':path, 'child':child, 'status':status, 'progress':progress, 'stage':stage, 'step':step, 'total':total, 'label':label, 'series':series, 'warnings':warnings}

def discover(paths, root):
    found = list(paths)
    if root and root.is_dir():
        try:
            found.extend(sorted((p for p in root.iterdir() if p.is_dir() and ((p/'progress.json').exists() or (p/'status.json').exists())),key=lambda p:p.name))
        except OSError: pass
    # Each seed remains separately selectable even after manager moves on.
    for path in list(found):
        if path.is_dir():
            try: found.extend(sorted(p for p in path.glob('seed*') if p.is_dir()))
            except OSError: pass
    return list(dict.fromkeys(str(Path(p).resolve()) for p in found))

def manager_view(path, allowed):
    data, error = read_json(path)
    if error: return None, error
    if not isinstance(data, dict) or data.get('status') not in ('running', 'failed', 'complete'):
        return None, '管理状态格式无效'
    run = data.get('run')
    if run is not None:
        if not isinstance(run, str): return None, '管理任务路径无效'
        resolved = str(Path(run).resolve())
        if resolved not in {str(Path(p).resolve()) for p in allowed}:
            return None, '管理任务路径不在指定的运行目录中'
    elif data['status'] == 'running':
        return None, '运行中的管理状态缺少任务路径'
    else:
        resolved = None
    return {**data, 'resolved_run': resolved}, None

def stage_label(stage):
    return {'initializing':'初始化', 'loading':'加载模型', 'starting_student_evaluation':'起始学生评测', 'training':'训练', 'evaluation':'评测', 'complete':'已完成', 'failed':'失败'}.get(stage, stage or '—')

def empty_curve_message(stage):
    if stage == 'starting_student_evaluation': return '正在评估起始模型，训练尚未开始，因此暂无 loss 曲线'
    if stage == 'training': return '训练已开始，正在等待首条 loss 记录'
    if stage == 'failed': return '任务失败，未读取到 loss 记录'
    if stage == 'complete': return '任务已完成，未读取到 loss 记录'
    return '尚无逐步损失记录'

class Monitor:
    def __init__(self, paths, root, manager_status=None):
        self.paths, self.root, self.manager_status = paths, root, manager_status
        self.follow = manager_status is not None
        self.window = tk.Tk(); self.window.title('训练监控（只读）'); self.window.geometry('950x640'); self.window.minsize(720,480)
        self.value = tk.StringVar(); self.information = tk.StringVar(); self.warning = tk.StringVar()
        frame=ttk.Frame(self.window,padding=12); frame.pack(fill='both',expand=True)
        ttk.Label(frame,text='实验目录（手动选择后暂停跟随）').pack(anchor='w')
        self.choice=ttk.Combobox(frame,textvariable=self.value,state='readonly'); self.choice.pack(fill='x',pady=(3,4))
        self.choice.bind('<<ComboboxSelected>>', lambda event: self.stop_follow())
        if manager_status: ttk.Button(frame,text='跟随当前任务',command=self.start_follow).pack(anchor='w',pady=(0,5))
        ttk.Label(frame,textvariable=self.information,justify='left',font=('Microsoft YaHei UI',10)).pack(anchor='w',fill='x')
        self.bar=ttk.Progressbar(frame,mode='determinate',maximum=100); self.bar.pack(fill='x',pady=(5,0))
        self.canvas=tk.Canvas(frame,background='white',highlightthickness=1,highlightbackground='#d0d0d0'); self.canvas.pack(fill='both',expand=True,pady=10)
        self.canvas.bind('<Configure>',lambda event:self.draw())
        ttk.Label(frame,textvariable=self.warning,foreground='#995522',wraplength=900).pack(anchor='w')
        ttk.Label(frame,text='只读取现有 JSON，每 2 秒刷新；损失曲线仅显示已记录的训练步。').pack(anchor='w',pady=(5,0))
        self.last = None; self.refresh()
    def stop_follow(self):
        self.follow = False
    def start_follow(self):
        self.follow = True
    def refresh(self):
        choices=discover(self.paths,self.root); self.choice['values']=choices
        manager, manager_error = (manager_view(self.manager_status, self.paths) if self.manager_status else (None, None))
        if self.follow and manager and manager['resolved_run']:
            self.value.set(manager['resolved_run'])
        if not self.value.get() and choices: self.value.set(choices[0])
        try:
            if self.value.get():
                d=snapshot(self.value.get()); self.last=d
                s,p=d['status'],d['progress']; state=s.get('status',p.get('status','未知'))
                if manager:
                    completed = manager.get('completed', [])
                    n = len(completed) if isinstance(completed, list) else '—'
                    manager_line = f"当前任务：种子 {manager.get('seed','—')} / {manager.get('objective','—')}　管理状态：{manager['status']}　已完成轮次：{n}/{len(self.paths)}　{'自动跟随' if self.follow else '手动查看'}"
                else:
                    manager_line = f"记录状态：{state}"
                progress=(f"{d['step'] if d['step'] is not None else '—'} / {d['total'] if d['total'] is not None else '—'}")
                elapsed=p.get('elapsed_seconds'); elapsed=f'{elapsed:.1f} 秒' if numeric(elapsed) else '—'
                metric='训练最近 loss：' if d['stage']=='training' else '最近训练 loss（非评测值）：'
                self.bar['value'] = min(100, max(0, 100*d['step']/d['total'])) if numeric(d['step']) and numeric(d['total']) and d['total'] > 0 else 0
                self.information.set(f"{manager_line}\n当前阶段：{stage_label(d['stage'])}　分支：{p.get('branch') or '—'}　{d['label']}：{progress}\n阶段耗时：{elapsed}　{metric}{p.get('loss','—')}\n当前记录：{d['child']}")
                notices = list(d['warnings'])
                if manager_error: notices.append('管理状态读取失败：' + manager_error)
                if manager and manager.get('error'): notices.append('管理任务失败：' + str(manager['error']))
                self.warning.set('；'.join(notices))
                self.draw()
            else: self.warning.set('没有找到实验目录。')
        except Exception as exc:
            self.warning.set(f'暂时无法读取：{exc}')
        self.window.after(2000,self.refresh)
    def draw(self):
        c=self.canvas; c.delete('all'); w=max(c.winfo_width(),200); h=max(c.winfo_height(),180)
        c.create_text(14,14,anchor='nw',text='训练损失（不同目标的数值尺度可能不同）',fill='#333')
        if not self.last: return
        series={k:v for k,v in self.last['series'].items() if v}
        if not series: c.create_text(w/2,h/2,text=empty_curve_message(self.last['stage']),fill='#777'); return
        pts=[p for values in series.values() for p in values]; xmax=max(x for x,y in pts); ymin=min(y for x,y in pts); ymax=max(y for x,y in pts)
        if ymax==ymin: ymax=ymin+1
        left,right,top,bottom=60,w-20,45,h-40
        c.create_line(left,top,left,bottom,right,bottom,fill='#777'); c.create_text(left-5,top,text=f'{ymax:.3g}',anchor='e'); c.create_text(left-5,bottom,text=f'{ymin:.3g}',anchor='e'); c.create_text(right,bottom+18,text=f'步 {int(xmax)}',anchor='e')
        colors={'opd':'#1769aa','continued_sft':'#c25122','training':'#397947'}
        for i,(name,values) in enumerate(series.items()):
            color=colors.get(name,'#333'); coords=[]
            for x,y in values: coords.extend([left+(right-left)*x/max(xmax,1),bottom-(bottom-top)*(y-ymin)/(ymax-ymin)])
            if len(coords)>=4:c.create_line(*coords,fill=color,width=2)
            elif coords:c.create_oval(coords[0]-2,coords[1]-2,coords[0]+2,coords[1]+2,fill=color)
            c.create_text(left+8+i*155,top+10,text=name,anchor='nw',fill=color)
    def run(self): self.window.mainloop()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,action='append',default=[],help='Experiment or manager directory; may repeat')
    parser.add_argument('--experiments-root',type=Path,help='Directory to discover experiments')
    parser.add_argument('--manager-status',type=Path,help='Manager JSON with active run; must match an explicit --run')
    args=parser.parse_args()
    if not args.run and not args.experiments_root: parser.error('Provide --run or --experiments-root')
    if args.manager_status and not args.run: parser.error('--manager-status requires explicit --run paths')
    Monitor(args.run,args.experiments_root,args.manager_status).run()
if __name__=='__main__': main()
