import json

import pytest

from scripts import manage_kl_mechanism as manager


def configure(monkeypatch, tmp_path):
    monkeypatch.setattr(manager, 'ROOT', tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path/'plan.json').write_text(json.dumps({'commit':'abc','worktree':str(tmp_path)}))
    monkeypatch.setattr(manager, 'validate_plan', lambda plan: None)
    monkeypatch.setattr(manager, 'git_state', lambda: {'dirty':False,'commit':'abc'})


def test_order_monitor_and_immediate_validation(monkeypatch, tmp_path):
    configure(monkeypatch,tmp_path)
    calls=[]
    monkeypatch.setattr(manager, 'run_child', lambda command,label: calls.append((command,label)) or True)
    monkeypatch.setattr(manager, 'summary', lambda plan,stage: calls.append(([], f'summary-{stage}')))
    manager.execute()
    labels=[label for _,label in calls]
    assert labels==['preflight']+[label for init,route in manager.ORDER
        for label in (f'train-{init}-{route}',f'eval-{init}-{route}',f'summary-{init}-{route}')]+['summary-final']
    for command,label in calls:
        if label.startswith('train-'):
            assert 'scripts.run_with_monitor' in command and 'scripts.run_kl_mechanism' in command
    assert json.loads((tmp_path/'manager-status.json').read_text())['status']=='complete'
    assert not (tmp_path/'manager.lock').exists()


def test_stop_and_failure_preserve_prior_outputs(monkeypatch, tmp_path):
    configure(monkeypatch,tmp_path)
    marker=tmp_path/'retained'; marker.write_text('untouched')
    calls=[]
    def child(command,label):
        calls.append(label)
        if label=='train-32-gap':
            (tmp_path/'STOP').touch()
            return False
        return True
    monkeypatch.setattr(manager,'run_child',child)
    manager.execute()
    assert calls==['preflight','train-32-gap']
    assert json.loads((tmp_path/'manager-status.json').read_text())['status']=='stopped'
    assert marker.read_text()=='untouched'
    (tmp_path/'STOP').unlink()
    def fail(command,label): raise RuntimeError('failure')
    monkeypatch.setattr(manager,'run_child',fail)
    with pytest.raises(RuntimeError): manager.execute()
    assert json.loads((tmp_path/'manager-status.json').read_text())['status']=='failed'
    assert marker.read_text()=='untouched' and not (tmp_path/'manager.lock').exists()


def test_singleton_lock(monkeypatch,tmp_path):
    configure(monkeypatch,tmp_path)
    (tmp_path/'manager.lock').write_text('other')
    with pytest.raises(FileExistsError): manager.execute()
    assert (tmp_path/'manager.lock').read_text()=='other'
