"""Private stdin-leased worker; no command line or synthetic production flags."""
import json
import hashlib
import os
from pathlib import Path
import sys
import threading
import time

from . import supervisor as s


def _authorize(ticket):
    if set(ticket) != {'owner','operation','control','arguments'}:
        raise ValueError('invalid worker lease')
    owner = ticket['owner']; root = s.run_path(owner['run'])
    # Windows venv python.exe is a redirector: Popen owns that launcher and
    # its real interpreter is one level below it, both inside the same job.
    parent_ok = owner['pid'] == os.getppid()
    if not parent_ok and sys.platform == 'win32':
        import psutil
        launcher = psutil.Process(os.getppid())
        parent_ok = launcher.ppid() == owner['pid'] and Path(launcher.exe()).resolve() == Path(sys.executable).resolve()
    if not parent_ok or s.read(root.parent/'.locks'/(root.name+'.lock')) != owner:
        raise ValueError('worker requires its live controller exclusive lease')
    control = Path(ticket['control'])
    if control != root.parent/'.processes'/(root.name+'-'+owner['token']) or control.resolve() != control:
        raise ValueError('invalid process evidence path')
    operation = ticket['operation']
    allowed = {op for steps in s.PHASES.values() for op in steps} | {'abort'}
    if operation not in allowed:
        raise ValueError('unsupported private phase')
    predecessors = {'prepare_audit':'prepare_generate', 'run_generate':'run_check', 'run_audit':'run_generate'}
    if operation in predecessors:
        receipt = s.read(control/(predecessors[operation]+'.json'))
        if receipt['returncode'] != 0 or receipt['controller_pid'] != owner['pid'] or receipt['exited'] > time.time():
            raise ValueError('predecessor has not exited successfully')
    with (control/(operation+'-claimed.json')).open('x',encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid(),operation=operation),stream)
    return root, control, operation


def main():
    ticket = json.loads(sys.stdin.buffer.read())
    root, control, operation = _authorize(ticket)
    # Monitor includes imports and records RSS separately from private commit.
    import psutil
    process = psutil.Process(); parent = psutil.Process(ticket['owner']['pid'])
    peaks = dict(rss_bytes=0, private_commit_bytes=0, controller_rss_bytes=0)
    stop = threading.Event()
    def sample():
        while not stop.is_set():
            try:
                if not parent.is_running():
                    os._exit(91)  # POSIX orphan guard; Windows also has kill-on-close job.
                info = process.memory_info()
                peaks['rss_bytes'] = max(peaks['rss_bytes'], info.rss, getattr(info,'peak_wset',0))
                peaks['private_commit_bytes'] = max(peaks['private_commit_bytes'], getattr(info,'private',0), getattr(info,'peak_pagefile',0))
                peaks['controller_rss_bytes'] = max(peaks['controller_rss_bytes'], parent.memory_info().rss)
            except psutil.Error:
                os._exit(92)
            stop.wait(.1)
    monitor = threading.Thread(target=sample, daemon=True); monitor.start()
    started = time.time()
    try:
        from . import pipeline as p
        p._WORKER_LEASE = (root, ticket['owner'], control)
        result = p._worker_stage(operation, root, ticket['arguments'])
        s.write(control/(operation+'-result.json'), dict(result=result))
        return 0
    except BaseException as error:
        s.write(control/(operation+'-result.json'), dict(error=str(error) or type(error).__name__, code=getattr(error,'code',type(error).__name__)))
        return 1
    finally:
        stop.set(); monitor.join()
        s.write(control/(operation+'-memory.json'), dict(**peaks, started=started, finished=time.time(),
            sampling_seconds=.1, pid=os.getpid(), operation=operation,
            source_manifest_sha256=hashlib.sha256((root/'source_manifest.json').read_bytes()).hexdigest() if (root/'source_manifest.json').exists() else None,
            model_modules_loaded=any(n=='torch' for n in sys.modules)))


if __name__ == '__main__':
    raise SystemExit(main())
