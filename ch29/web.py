"""Run a FastMCP server over HTTP in a listing's event loop."""
import asyncio
import contextlib


@contextlib.asynccontextmanager
async def serving(server, port: int, **options):
    """Serve on 127.0.0.1:port for one block, then stop."""
    task = asyncio.create_task(server.run_http_async(
        show_banner=False, host="127.0.0.1", port=port,
        log_level="critical", **options))
    try:
        await until_open(port, task)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        task.cancel()                       # stop the server
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def until_open(port: int, task=None, seconds=20.0) -> None:
    """Wait until something listens on the port."""
    for _ in range(int(seconds / 0.05)):
        if task is not None and task.done():
            task.result()                   # raise its error
        try:
            _, writer = await asyncio.open_connection(
                "127.0.0.1", port)
            writer.close()
            return
        except OSError:
            await asyncio.sleep(0.05)
    raise TimeoutError(f"nothing listens on port {port}")
