import json
from pathlib import Path
from scripts.monitor_training import discover, snapshot

def put(p, data):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data),encoding='utf-8')

def test_manager_training_and_both_loss_curves(tmp_path):
    child=tmp_path/'seed42'; put(tmp_path/'status.json',{'status':'running','seed':42,'output':str(child)})
    put(child/'config.json',{'max_steps':64,'eval_samples':128}); put(child/'progress.json',{'stage':'training','step':3,'branch':'opd','loss':.2})
    put(child/'opd'/'trajectories.json',[{'step':1,'loss':.8},{'step':2,'loss':.2}]); put(child/'continued_sft'/'trajectories.json',[{'step':1,'loss':.3}])
    x=snapshot(tmp_path)
    assert (x['label'],x['step'],x['total'])==('训练步',3,64)
    assert x['series']['opd']==[(1,.8),(2,.2)] and x['series']['continued_sft']==[(1,.3)]
    assert str(child.resolve()) in discover([tmp_path],None)

def test_eval_complete_and_partially_written(tmp_path):
    put(tmp_path/'config.json',{'eval_samples':128}); put(tmp_path/'progress.json',{'stage':'evaluation','step':13,'loss':.1})
    x=snapshot(tmp_path); assert (x['label'],x['step'],x['total'])==('评测样本',13,128)
    (tmp_path/'progress.json').write_text('{',encoding='utf-8'); x=snapshot(tmp_path); assert x['warnings']
    put(tmp_path/'progress.json',{'stage':'complete','step':128}); assert snapshot(tmp_path)['step'] is None

def test_history_and_missing_future_directory(tmp_path):
    put(tmp_path/'train_history.json',[{'step':1,'loss':.5},{'step':2,'loss':.25}]); put(tmp_path/'progress.json',{'stage':'training','step':2,'total_steps':64})
    assert snapshot(tmp_path)['series']['training']==[(1,.5),(2,.25)]
    future=tmp_path/'future'; assert str(future.resolve()) in discover([future],None) and snapshot(future)['warnings']

def test_teacher_evaluation_progress(tmp_path):
    put(tmp_path/'status.json',{'status':'incomplete'})
    put(tmp_path/'progress.json',{'stage':'evaluation','completed':17,'total':128})
    x=snapshot(tmp_path)
    assert (x['label'],x['step'],x['total'])==('评测样本',17,128)

def test_completed_teacher_counter_remains_visible(tmp_path):
    put(tmp_path/'progress.json',{'stage':'complete','completed':128,'total':128})
    x=snapshot(tmp_path)
    assert (x['label'],x['step'],x['total'])==('已完成',128,128)
