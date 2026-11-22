"""Real worker processes: exit ordering, leases, kill/reap, lightweight parent."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from cvar_portfolio.q5_multiasset import supervisor as s
from cvar_portfolio.q5_multiasset import output_paths


WORKER = r'''
import json,os,sys,time
from pathlib import Path
from cvar_portfolio.q5_multiasset import supervisor as s
from cvar_portfolio.q5_multiasset import output_paths
from cvar_portfolio.q5_multiasset.phase_worker import _authorize
s.REPO=Path(sys.argv[1])
output_paths.EXTERNAL_OUTPUT_ROOT=Path(sys.argv[3])
ticket=json.loads(sys.stdin.buffer.read())
root,control,operation=_authorize(ticket)
s.write(control/'active.json', {'phase':'prepare'})
if operation=='prepare_generate':
    from cvar_portfolio.q5_multiasset import sources
    sources._REPO=s.REPO
    assert sources.reserve_run(root.parent,root.name)==root
    s.write(root/'status.json', {'status':'preflight_passed'})
    (root/'partial-evidence.txt').write_text('retain this failed worker evidence')
    (control/'worker-pid').write_text(str(os.getpid()))
    if sys.argv[2]=='interrupt':time.sleep(30)
    if sys.argv[2]=='crash':os._exit(17)
    (control/'generated').write_text(str(os.getpid()))
if operation=='prepare_audit':
    import psutil
    assert not psutil.pid_exists(int((control/'generated').read_text()))
if operation=='abort':
    from cvar_portfolio.q5_multiasset import pipeline as p
    p._fail(root,ValueError(ticket['arguments']['error']),'prepare')
    p.manifest(root)
    (control/'aborted').write_text('sealed')
s.write(control/(operation+'-result.json'), {'result':{'operation':operation}})
'''


@pytest.mark.parametrize('mode',['normal','crash','interrupt'])
@pytest.mark.parametrize('external',[False,True])
def test_real_worker_exit_order_failure_and_reaping(tmp_path_factory,monkeypatch,mode,external):
    # Evidence filenames include operation names and two UUIDs on Windows.
    tmp_path=tmp_path_factory.mktemp('w')
    monkeypatch.setattr(s,'REPO',tmp_path)
    output=tmp_path/'external/q5-stock-bond-gold'
    monkeypatch.setattr(output_paths,'EXTERNAL_OUTPUT_ROOT',output)
    root=(output if external else tmp_path/'artifacts/q5-stock-bond-gold')/'run'
    actual_popen=subprocess.Popen
    def spawn(command,**kwargs):
        child=actual_popen([sys.executable,'-B','-c',WORKER,str(tmp_path),mode,str(output)],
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
    # Component tests elsewhere may have imported models into pytest. No
    # production setting changes: only this fixture's import registry is
    # temporarily isolated, and child processes remain fresh interpreters.
    for name in tuple(sys.modules):
        if name=='torch' or name.startswith('q5risk.'):
            monkeypatch.delitem(sys.modules,name)
    if mode=='normal':
        s.dispatch('prepare',root)
    else:
        with pytest.raises((KeyboardInterrupt,s.ProcessError)):
            s.dispatch('prepare',root)
    control=next((root.parent/'.processes').iterdir())
    if mode=='normal':
        first=s.read(control/'prepare_generate.json');second=s.read(control/'prepare_audit.json')
        assert first['exited']<=second['started'] and first['pid']!=second['pid']
    else:
        assert (control/'aborted').is_file()
        assert not (control/'prepare_audit.json').exists()
        assert s.read(control/'abort.json')['returncode']==0
        assert s.read(root/'status.json')['status']=='failed'
        assert 'partial-evidence.txt' in s.read(root/'manifest.json')['files']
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
