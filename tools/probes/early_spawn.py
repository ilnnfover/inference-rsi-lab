"""One-use, pre-imported spawn interpreters for the standalone Linux TP2 probe.

The normal SpawnProcess.start() still supplies the real target, arguments,
multiprocessing preparation data, resource tracker and all live descriptors.
Only the interpreter and import of the target module move before start().
"""

import ctypes
import importlib
import io
import json
import os
import signal
import socket
import sys
from contextlib import closing, contextmanager, suppress
from multiprocessing import (
    context,
    popen_spawn_posix,
    reduction,
    resource_tracker,
    spawn,
    util,
)

# File numbers in two independently exec'd interpreters need not coincide.
_received = []


class _Descriptor:
    def __init__(self, index):
        self.index = index

    def detach(self):
        return _received[self.index]


class _PreparedPopen(popen_spawn_posix.Popen):
    DupFd = _Descriptor

    def __init__(self, proc, slot):
        self.slot = slot
        super().__init__(proc)

    def duplicate_for_child(self, fd):
        self._fds.append(fd)
        return len(self._fds) - 1

    def _launch(self, proc):
        # Keep CPython's spawn serialization, including reducers for Pipe,
        # Queue and synchronization primitives. Never serialize real work early.
        tracker = resource_tracker.getfd()
        buf = io.BytesIO()
        context.set_spawning_popen(self)
        try:
            reduction.dump(spawn.get_preparation_data(proc.name), buf)
            reduction.dump(proc, buf)
        finally:
            context.set_spawning_popen(None)
        if len(self._fds) > 240:
            raise ValueError("too many descriptors for one handoff")
        read_end, write_end = os.pipe()
        try:
            # The stream also serves as the parent sentinel after unpickling.
            channel = self.slot.channel
            reduction.sendfds(channel, [tracker, write_end, *self._fds])
            channel.sendall(buf.getbuffer())
            self.sentinel = read_end
            self.pid = self.slot.pid
            self.finalizer = util.Finalize(self, util.close_fds, (read_end, channel.detach()))
            self.slot.pid = None
        except BaseException:
            os.close(read_end)
            raise
        finally:
            os.close(write_end)


def _bootstrap():
    # A failed/abandoned EngineCore must not strand speculative TP interpreters.
    parent = int(sys.argv[2])
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:  # PR_SET_PDEATHSIG
        raise RuntimeError("lost prelaunch parent")
    with socket.socket(fileno=3) as channel:
        with channel.makefile("rb", buffering=0) as incoming:
            spec = json.loads(incoming.readline(65536))
        with prepared(spec.get("children", {}), timeout=spec["timeout"]):
            importlib.import_module(spec["module"])
            if spec.get("check_runtime"):
                from tools.probes.import_workers import check_runtime

                check_runtime()
            if resource_tracker._resource_tracker._fd is not None:
                raise RuntimeError("preload started an independent resource tracker")
            channel.sendall(b"R")
            tracker, _sentinel, *received = reduction.recvfds(channel, 242)
            for fd in (tracker, _sentinel, *received):
                os.set_inheritable(fd, False)
            _received[:] = received
            # As in native spawn, write_end stays open until process exit.
            # From here on vLLM's own shutdown and death pipes own cleanup.
            libc.prctl(1, 0, 0, 0, 0)
            spawn.spawn_main(pipe_handle=channel.detach(), tracker_fd=tracker)


class _Slot:
    def __init__(self, spec, timeout):
        self.pid = None
        self.env = dict(os.environ, **spec.get("env", {}))
        self.exe = spawn.get_executable()
        self.cwd = os.getcwd()
        self.affinity = os.sched_getaffinity(0)
        self.channel, child = socket.socketpair()
        try:
            with child:
                self.channel.settimeout(timeout)
                args = [self.exe, *util._args_from_interpreter_flags(), "-c",
                        "from tools.probes.early_spawn import _bootstrap; _bootstrap()",
                        "--multiprocessing-fork", str(os.getpid())]
                # posix_spawn does not close inheritable descriptors by default.
                # Only stdio and the single-use control socket may survive exec.
                actions = [(os.POSIX_SPAWN_DUP2, child.fileno(), 3)]
                for fd in map(int, os.listdir("/proc/self/fd")):
                    with suppress(OSError):
                        if fd > 3 and os.get_inheritable(fd):
                            actions.append((os.POSIX_SPAWN_CLOSE, fd))
                self.pid = os.posix_spawn(self.exe, args, self.env, file_actions=actions)
                message = json.dumps(dict(spec, timeout=timeout)).encode() + b"\n"
                if len(message) > 65536:
                    raise ValueError("preload specification too large")
                self.channel.sendall(message)
        except BaseException:
            self.close()
            raise

    def ready(self):
        if (self.exe != spawn.get_executable() or os.getcwd() != self.cwd
                or os.sched_getaffinity(0) != self.affinity or self.env != dict(os.environ)):
            raise ValueError("launch environment changed")
        if self.channel.recv(1) != b"R":
            raise EOFError("preload exited")

    def close(self):
        self.channel.close()
        if self.pid is not None:
            with suppress(ProcessLookupError):
                os.kill(self.pid, signal.SIGKILL)
            os.waitpid(self.pid, 0)
            self.pid = None


def matches(proc, spec):
    target = proc._target
    return (getattr(target, "__module__", None), getattr(target, "__qualname__", None)) == (
        spec["module"], spec["target"])


@contextmanager
def prepared(specs, *, timeout=90):
    """Scope the hook to this one probe process and the named spawn targets."""
    if not specs:
        yield
        return
    slots = {}
    original = context.SpawnProcess._Popen

    def launch(proc):
        slot = slots.pop(proc.name, None)
        if slot is None:
            return original(proc)
        with closing(slot):
            try:
                if not matches(proc, specs[proc.name]):
                    raise ValueError("unexpected spawn target")
                slot.ready()
            except (OSError, EOFError, ValueError) as exc:
                print(f"RSI spawn fallback {proc.name} {exc}", flush=True)
            else:
                # Past this point the child may have started real work.
                # Never retry an ambiguous handoff inside the same engine.
                popen = _PreparedPopen(proc, slot)
                print(f"RSI spawn prepared {proc.name}", flush=True)
                return popen
        return original(proc)

    try:
        for name, spec in specs.items():
            try:
                slots[name] = _Slot(spec, timeout)
            except (OSError, ValueError) as exc:
                print(f"RSI spawn fallback {name} {exc}", flush=True)
        context.SpawnProcess._Popen = staticmethod(launch)
        yield
    finally:
        context.SpawnProcess._Popen = staticmethod(original)
        for slot in slots.values():
            slot.close()
