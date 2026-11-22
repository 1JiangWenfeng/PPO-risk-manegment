"""Standard-library-only controller. Each phase starts after its predecessor exits.

The lock and one-use stdin lease are owned by the controller, never a worker.
Worker output/measurements live outside the sealed research directory, so even
an abruptly terminated worker leaves evidence without changing an old seal.
"""
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

REPO = Path(__file__).resolve().parents[3]
PHASES = {'preflight': ('preflight',),
          'prepare': ('prepare_generate', 'prepare_audit'),
          'run': ('run_check', 'run_generate', 'run_audit')}


class ProcessError(ValueError):
    def __init__(self, message, code='WORKER_FAILED'):
        super().__init__(message)
        self.code = code


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    with temp.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def run_path(out):
    supplied = Path(out).absolute()
    resolved = supplied.resolve()
    if (supplied != resolved or resolved.parent != (REPO/'artifacts/q5-stock-bond-gold').resolve()
            or resolved.name.startswith('.')):
        raise ProcessError('output must be a direct, nonlinked research run', 'OUTPUT_PATH')
    return resolved


@contextmanager
def lease(out):
    folder = out.parent/'.locks'; folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve() != folder.absolute():
        raise ProcessError('linked lock directory')
    lock = folder/(out.name+'.lock')
    value = dict(pid=os.getpid(), run=str(out), token=uuid4().hex)
    try:
        with lock.open('x', encoding='utf-8') as stream:
            json.dump(value, stream); stream.flush(); os.fsync(stream.fileno())
    except FileExistsError as error:
        raise ProcessError(f'run locked: {out}', 'RUN_LOCKED') from error
    try:
        yield value
    finally:
        if read(lock) == value:
            lock.unlink()


class ProcessTree:
    """Kill-on-close Windows job; POSIX workers use a dedicated process group.

    The child blocks on stdin until job assignment, eliminating the startup
    window in which it could launch scientific work outside the owned job.
    """
    def __init__(self):
        self.handle = None
        if sys.platform == 'win32':
            from ctypes import wintypes as w
            class Basic(ctypes.Structure):
                _fields_ = [('user', ctypes.c_int64), ('job', ctypes.c_int64),
                            ('flags', w.DWORD), ('minimum', ctypes.c_size_t),
                            ('maximum', ctypes.c_size_t), ('processes', w.DWORD),
                            ('affinity', ctypes.c_size_t), ('priority', w.DWORD), ('scheduling', w.DWORD)]
            class IO(ctypes.Structure):
                _fields_ = [(name, ctypes.c_uint64) for name in ('read_ops','write_ops','other_ops','read','write','other')]
            class Extended(ctypes.Structure):
                _fields_ = [('basic', Basic), ('io', IO), ('process_limit', ctypes.c_size_t),
                            ('job_limit', ctypes.c_size_t), ('process_peak', ctypes.c_size_t), ('job_peak', ctypes.c_size_t)]
            self.api = ctypes.WinDLL('kernel32', use_last_error=True)
            self.api.CreateJobObjectW.restype = w.HANDLE
            self.api.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
            self.api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
            self.api.CloseHandle.argtypes = [w.HANDLE]
            self.handle = self.api.CreateJobObjectW(None, None)
            info = Extended(); info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not self.handle or not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
                self.close()
                raise OSError(ctypes.get_last_error(), 'cannot establish worker job')

    def assign(self, child):
        if self.handle and not self.api.AssignProcessToJobObject(self.handle, int(child._handle)):
            raise OSError(ctypes.get_last_error(), 'cannot assign worker to kill-on-close job')

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle); self.handle = None

    def stop(self, child):
        if sys.platform == 'win32':
            self.close()
        else:
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        if child.poll() is None:
            child.kill()
        child.wait()


def _child(operation, out, owner, control, arguments=None):
    record = control/(operation+'.json')
    result_path = control/(operation+'-result.json')
    ticket = dict(owner=owner, operation=operation, control=str(control), arguments=arguments or {})
    tree = ProcessTree(); child = None
    started = time.time()
    try:
        with (control/(operation+'.stdout')).open('xb') as stdout, (control/(operation+'.stderr')).open('xb') as stderr:
            child = subprocess.Popen([sys.executable, '-B', '-m', 'cvar_portfolio.q5_multiasset.phase_worker'],
                cwd=REPO, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                env={**os.environ, 'PYTHONDONTWRITEBYTECODE':'1', 'PYTHONPATH':str(REPO/'src')},
                start_new_session=sys.platform != 'win32')
            tree.assign(child)
            child.stdin.write(json.dumps(ticket).encode('utf-8')); child.stdin.close()
            child.wait()
        write(record, dict(operation=operation, pid=child.pid, controller_pid=os.getpid(),
                           started=started, exited=time.time(), returncode=child.returncode))
        if child.returncode:
            detail = read(result_path) if result_path.exists() else {}
            raise ProcessError(detail.get('error', f'{operation} worker exit {child.returncode}; see {control}'),
                               detail.get('code', 'WORKER_FAILED'))
        return read(result_path)['result']
    finally:
        if child is not None and child.poll() is None:
            tree.stop(child)
            write(record, dict(operation=operation, pid=child.pid, controller_pid=os.getpid(),
                               started=started, exited=time.time(), returncode=child.returncode, interrupted=True))
        tree.close()


def dispatch(phase, out, **arguments):
    # A previously loaded model must not silently become controller overhead.
    if any(name == 'torch' or name.startswith('q5risk.') for name in sys.modules):
        raise ProcessError('launch the public CLI from a fresh process; controller has loaded model libraries')
    out = run_path(out)
    with lease(out) as owner:
        controls = out.parent/'.processes'; controls.mkdir(exist_ok=True)
        if controls.resolve() != controls.absolute():
            raise ProcessError('linked process evidence directory')
        control = controls/(out.name+'-'+owner['token']); control.mkdir()
        write(control/'controller.json', dict(pid=os.getpid(), phase=phase, run=str(out),
              model_modules_loaded=False, started=time.time()))
        try:
            for operation in PHASES[phase]:
                result = _child(operation, out, owner, control, arguments)
                if result.get('reuse'):
                    return result['status']
            return result
        except BaseException as error:
            # Worker activates only after checkpoint/identity validation. Thus
            # rejected old, forged, failed or completed runs remain untouched.
            if (control/'active.json').exists():
                try:
                    _child('abort', out, owner, control, dict(error=str(error), code=getattr(error,'code',type(error).__name__), phase=phase))
                except BaseException as cleanup_error:
                    write(control/'cleanup-error.json', dict(error=str(cleanup_error)))
            raise


def preflight(config, out, *, previous_run=None, reason=None):
    return dispatch('preflight', out, config=str(Path(config).resolve()),
                    previous_run=str(Path(previous_run).resolve()) if previous_run else None, reason=reason)


def prepare(out):
    return dispatch('prepare', out)


def run_matrix(out):
    return dispatch('run', out)
