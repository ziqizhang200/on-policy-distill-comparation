from types import SimpleNamespace
import sys
from scripts import run_with_monitor

def test_wrapper_forwards_exact_arguments_and_failure(monkeypatch,tmp_path):
    calls=[]
    monkeypatch.setattr(run_with_monitor.subprocess,'Popen',lambda *a,**k:calls.append(('gui',a,k)))
    monkeypatch.setattr(run_with_monitor.subprocess,'run',lambda *a,**k:(calls.append(('train',a,k)) or SimpleNamespace(returncode=19)))
    a=tmp_path/'one dir'; b=tmp_path/'two'; result=run_with_monitor.main(['--run',str(a),'--run',str(b),'--','scripts.run_sft_baseline','--output',str(a),'--config','x.json'])
    assert result==19
    assert calls[0][1][0][-4:]==['--run',str(a),'--run',str(b)]
    assert calls[1][1][0]==[sys.executable,'-m','scripts.run_sft_baseline','--output',str(a),'--config','x.json']
    assert calls[1][2]['check'] is False

def test_manager_status_passed_to_monitor(monkeypatch,tmp_path):
    calls=[]
    monkeypatch.setattr(run_with_monitor.subprocess,'Popen',lambda *a,**k:calls.append(a[0]))
    monkeypatch.setattr(run_with_monitor.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0))
    status=tmp_path/'manager.json'
    assert run_with_monitor.main(['--run',str(tmp_path/'run'),'--manager-status',str(status),'--','fake.module'])==0
    assert calls[0][-2:]==['--manager-status',str(status)]
