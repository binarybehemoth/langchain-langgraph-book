"""running(app, port): serve an ASGI app for a listing."""
import threading
import time
from contextlib import contextmanager

import uvicorn


@contextmanager
def running(app, port: int, **config):
    """Serve app on 127.0.0.1:port in a thread and yield its URL;
    on leaving, stop the server and wait until the port is free.
    config: more uvicorn.Config arguments (loop=, ...)."""
    server = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="warning",
        **config))
    worker = threading.Thread(target=server.run, daemon=True)
    worker.start()
    while not server.started:
        if not worker.is_alive():
            raise RuntimeError(f"nothing serves port {port}")
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        worker.join()
