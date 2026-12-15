"""Opt-in CPU test of the pinned worker's parent EOF and idle queue cancellation."""

import multiprocessing
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from vllm.v1.executor.multiproc_executor import MessageQueue, WorkerProc


def check():
    writer = MessageQueue(1, 1, max_chunk_bytes=4096, max_chunks=2)
    reader = MessageQueue.create_from_handle(writer.export_handle(), 0)
    stopped = threading.Event()
    worker = SimpleNamespace(rpc_broadcast_mq=reader, worker_response_mq=None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        ready = pool.submit(reader.wait_until_ready)
        writer.wait_until_ready()
        ready.result(timeout=5)
        receive, send = multiprocessing.Pipe(duplex=False)
        with receive, send:
            WorkerProc.monitor_death_pipe(worker, receive, stopped)
            waiting = pool.submit(reader.dequeue, timeout=10)
            time.sleep(0.2)
            if waiting.done() or stopped.is_set():
                raise AssertionError("queue did not wait")
            start = time.monotonic()
            send.close()
            if not stopped.wait(5):
                raise AssertionError("parent EOF went unnoticed")
            try:
                waiting.result(timeout=5)
            except RuntimeError as exc:
                if "cancelled" not in str(exc):
                    raise
            else:
                raise AssertionError("queue returned data")
            print("EOF to idle reader cancelled (s)", time.monotonic() - start)
    writer.shutdown()


if __name__ == "__main__":
    check()
