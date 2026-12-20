"""Computing word attributions ahead of time, without doing the same work twice.

The first question about a line waits about 20 seconds for its Captum attributions on a CPU. When a line
stays selected for a moment, the page asks for a warm-up, so the attributions are usually ready when the
question arrives. Two rules keep this cheap on a small server:
- one warm-up at a time per session: selecting lines quickly does not start one job per line;
- one computation per pair: a question or the Captum page that needs a pair whose warm-up is still
  running waits for it instead of computing it again.
"""
import logging
import threading

logger = logging.getLogger(__name__)

_registry_lock = threading.Lock()
_key_locks = {}
_session_jobs = {}   # session key -> (pair key, thread)


def _lock_for(key):
    with _registry_lock:
        return _key_locks.setdefault(key, threading.Lock())


def once_per_key(key, get_cached, compute):
    """Return the cached result for key, or compute it, with at most one computation per key at a time."""
    cached = get_cached()
    if cached is not None:
        return cached
    with _lock_for(key):
        cached = get_cached()          # another thread may have finished it while this one waited
        return cached if cached is not None else compute()


def warm(session_key, key, get_cached, compute):
    """Start computing key in the background. Returns "cached", "started", "running" (this key is already
    being warmed for this session) or "busy" (another key is being warmed for this session; skipped)."""
    if get_cached() is not None:
        return "cached"
    with _registry_lock:
        job = _session_jobs.get(session_key)
        if job is not None and job[1].is_alive():
            return "running" if job[0] == key else "busy"
        thread = threading.Thread(target=_run, args=(key, get_cached, compute), daemon=True)
        _session_jobs[session_key] = (key, thread)
        thread.start()
    return "started"


def _run(key, get_cached, compute):
    try:
        once_per_key(key, get_cached, compute)
    except Exception:
        logger.exception("Warming the attributions of %s failed.", key)
