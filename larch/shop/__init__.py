"""Larch & Lantern: the shop behind every chapter.

    from larch import shop
    s = shop.open()                 # a fresh working copy
    s.get_order("LL-10423")
    shop.get_order("LL-10423")      # the same, default shop

open() copies a master database (built once from the seeded
generator in db.py and cached) into a temporary folder, so a
listing never changes what the next listing sees.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from larch.shop import db
from larch.shop.services import SERVICES, ServiceError, Shop

__all__ = ["open", "Shop", "ServiceError", "default", "use",
           "reset_work", "cache_dir", *SERVICES]


def cache_dir() -> Path:
    """Where master databases are cached.

    LARCH_CACHE (or LARCH_CACHE_DIR) if set; else the book's
    build/cache folder when the package sits in the book's tree;
    else a temp folder.
    """
    env = os.environ.get("LARCH_CACHE") or os.environ.get(
        "LARCH_CACHE_DIR")
    if env:
        folder = Path(env)
    else:
        book = Path(__file__).resolve().parents[4]
        temp = Path(tempfile.gettempdir()) / "larch-cache"
        folder = (book / "build" / "cache"
                  if (book / "build").is_dir() else temp)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _fingerprint(seed: int) -> str:
    """Changes whenever the generator or its seed data change."""
    h = hashlib.sha256(f"seed={seed}".encode())
    files = [Path(db.__file__)]
    files += sorted(db.SEED_DIR.glob("*.txt"))
    for path in files:
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


_build_lock = threading.Lock()


def _master(seed: int) -> Path:
    """The cached master database for seed (built if missing)."""
    name = f"master-seed{seed}-{_fingerprint(seed)}.db"
    path = cache_dir() / name
    with _build_lock:
        if not path.exists():
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            db.build(tmp, seed=seed)
            try:
                os.replace(tmp, path)  # atomic: never half-built
            except OSError:            # another process won
                tmp.unlink(missing_ok=True)
            stale = cache_dir().glob(f"master-seed{seed}-*.db")
            for old in stale:
                if old != path:        # built from older sources
                    old.unlink(missing_ok=True)
    return path


_swept = False


def _sweep(max_age: float = 86_400.0, most: int = 50) -> None:
    """Once per process: delete copies a killed run left behind."""
    global _swept
    if _swept:
        return
    _swept = True
    limit = time.time() - max_age        # older than a day
    temp = Path(tempfile.gettempdir())
    for n, folder in enumerate(temp.glob("larch-shop-*")):
        if n >= most:                    # a bounded delay
            break
        try:
            if folder.stat().st_mtime < limit:
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            pass


def open(fresh: bool = True, seed: int = 7,
         failure_rate: float = 0.0,
         latency: float = 0.15) -> Shop:
    """Open a shop bound to the virtual clock.

    fresh=True (the default) gives a private copy in a temporary
    folder, deleted by close(), or without it when the shop is
    no longer used or the program ends. fresh=False reopens one
    persistent working copy per seed that keeps its changes
    across processes (for durable-execution chapters);
    reset_work() discards it.
    """
    master = _master(seed)
    if fresh:
        _sweep()
        folder = Path(tempfile.mkdtemp(prefix="larch-shop-"))
        path = folder / "shop.db"
        shutil.copyfile(master, path)
        return Shop(path, seed=seed, failure_rate=failure_rate,
                    latency=latency, temp_dir=folder)
    path = cache_dir() / f"work-seed{seed}-{master.stem[-12:]}.db"
    if not path.exists():
        shutil.copyfile(master, path)
    return Shop(path, seed=seed, failure_rate=failure_rate,
                latency=latency)


def reset_work(seed: int = 7) -> None:
    """Delete the persistent copies made by open(fresh=False)."""
    for path in cache_dir().glob(f"work-seed{seed}-*.db"):
        path.unlink(missing_ok=True)


# ---------------------------------------------------------------
# The default shop used by module-level functions and the tools
# ---------------------------------------------------------------

_default: Shop | None = None
_default_lock = threading.Lock()


def default() -> Shop:
    """The shared shop (opened fresh on first use)."""
    global _default
    with _default_lock:
        if _default is None:
            _default = open()
        return _default


def use(shop: Shop) -> Shop:
    """Make shop the default (e.g. one with failures injected)."""
    global _default
    with _default_lock:
        if _default is not None and _default is not shop:
            _default.close()
        _default = shop
    return shop


def _reset_default() -> None:
    """Close the default shop; the next use opens a fresh one.

    larch.reset() calls this.
    """
    global _default
    with _default_lock:
        if _default is not None:
            _default.close()
        _default = None


def _on_default(name: str) -> Callable[..., Any]:
    """A module-level twin of Shop.<name> for the default shop."""
    method = getattr(Shop, name)

    @functools.wraps(method)
    def call(*args: Any, **kwargs: Any) -> Any:
        return getattr(default(), name)(*args, **kwargs)

    params = list(inspect.signature(method).parameters.values())
    call.__signature__ = inspect.Signature(params[1:])
    return call


search_products = _on_default("search_products")
get_product = _on_default("get_product")
check_stock = _on_default("check_stock")
get_order = _on_default("get_order")
track_shipment = _on_default("track_shipment")
get_customer = _on_default("get_customer")
list_orders = _on_default("list_orders")
refund_order = _on_default("refund_order")
create_return = _on_default("create_return")
create_ticket = _on_default("create_ticket")
send_email = _on_default("send_email")
search_handbook = _on_default("search_handbook")
run_sql = _on_default("run_sql")
