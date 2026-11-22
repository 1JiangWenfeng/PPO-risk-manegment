"""Real worker processes: exit ordering, leases, kill/reap, lightweight parent."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from cvar_portfolio.q5_multiasset import supervisor as s


WORKER = r'''
import json,os,sys,time
from pathlib import Path
from cvar_portfolio.q5_multiasset import supervisor as s
from cvar_portfolio.q5_multiasset.phase_worker import _authorize
s.REPO=Path(sys.argv[1])
ticket=json.loads(sys.stdin.buffer.read())
root,control,operation=_authorize(ticket)
s.write(control/'active.json', {'phase':'prepare'})
if operation=='prepare_generate':
    (control/'worker-pid').write_text(str(os.getpid()))
    if sys.argv[2]=='interrupt':time.sleep(30)
    if sys.argv[2]=='crash':os._exit(17)
    (control/'generated').write_text(str(os.getpid()))
if operation=='prepare_audit':
    import psutil
    assert not psutil.pid_exists(int((control/'generated').read_text()))
if operation=='abort':(control/'aborted').write_text('sealed')
s.write(control/(operation+'-result.json'), {'result':{'operation':operation}})
'''


@pytest.mark.parametrize('mode',['normal','crash','interrupt'])
def test_real_worker_exit_order_failure_and_reaping(tmp_path,monkeypatch,mode):
    monkeypatch.setattr(s,'REPO',tmp_path)
    root=tmp_path/'artifacts/q5-stock-bond-gold/run'
    actual_popen=subprocess.Popen
    def spawn(command,**kwargs):
        child=actual_popen([sys.executable,'-B','-c',WORKER,str(tmp_path),mode],
            **{**kwargs,'cwd':Path.cwd(),'env':{**os.environ,'PYTHONPATH':str(Path('src').resolve())}})
        if mode=='interrupt' and not (root.parent/'.processes').exists():
            pytest.fail('controller evidence missing')
        if mode=='interrupt' and command[-1].endswith('phase_worker'):
            wait=child.wait
            triggered=False
            def interrupt_once(*args,**kw):
                nonlocal triggered
                # Only interrupt generation; abort must be allowed to finish.
                if not triggered and not list((root.parent/'.processes').glob('*/prepare_generate.json')):
                    triggered=True
                    import time
                    deadline=time.monotonic()+10
                    while not list((root.parent/'.processes').glob('*/worker-pid')):
                        if time.monotonic()>deadline:raise TimeoutError('worker startup')
                        time.sleep(.01)
                    raise KeyboardInterrupt()
                return wait(*args,**kw)
            child.wait=interrupt_once
        return child
    monkeypatch.setattr(s.subprocess,'Popen',spawn)
    # The pytest host may contain torch from unrelated component fixtures;
    # dispatch's lightweight assertion is tested in its own fresh process below.
    with s.lease(root) as owner:
        control=root.parent/'.processes'/('run-'+owner['token']);control.mkdir(parents=True)
        if mode=='normal':
            s._child('prepare_generate',root,owner,control)
            s._child('prepare_audit',root,owner,control)
            first=s.read(control/'prepare_generate.json');second=s.read(control/'prepare_audit.json')
            assert first['exited']<=second['started'] and first['pid']!=second['pid']
        else:
            with pytest.raises((KeyboardInterrupt,s.ProcessError)):
                s._child('prepare_generate',root,owner,control)
            s._child('abort',root,owner,control)
            assert (control/'aborted').is_file()
            assert not (control/'prepare_audit.json').exists()
        import psutil
        assert not psutil.pid_exists(int((control/'worker-pid').read_text()))
    assert not (root.parent/'.locks/run.lock').exists()


def test_private_worker_rejects_direct_invocation_and_parent_is_lightweight():
    script='from cvar_portfolio.q5_multiasset import supervisor; import sys,json; print(json.dumps([n for n in sys.modules if n.split(".")[0] in ("torch","numpy","pandas","q5risk")]))'
    result=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)==[]
    denied=subprocess.run([sys.executable,'-B','-m','cvar_portfolio.q5_multiasset.phase_worker'],
                          input='{}',capture_output=True,text=True)
    assert denied.returncode!=0 and 'invalid worker lease' in denied.stderr


def test_model_loaded_controller_rejected_before_mutation(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'torch',object())
    with pytest.raises(s.ProcessError,match='fresh process'):
        s.prepare(tmp_path/'uncreated')
    assert not list(tmp_path.iterdir())
