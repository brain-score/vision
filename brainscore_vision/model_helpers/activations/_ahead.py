"""Ordered prefetch: items prepared in worker threads ahead of their use, given in the order of the items.

The same text is in the unified repository (``brainscore/model_helpers/_ahead.py``); change both together.
"""
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor


def default_workers() -> int:
    """``min(8, cores - 2)``, at least 1; the cores are those that this process may use."""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:  # no CPU sets on this platform
        cores = os.cpu_count() or 1
    return min(8, max(1, cores - 2))


class Ahead:
    """``prepare(item)`` of each item, in the order of ``items``, made in ``workers`` threads ahead of its use.

    At most ``workers + 1`` prepared items wait. ``next()`` gives the next prepared item. An error of ``prepare`` is
    raised by the ``next()`` of its item, with its own type, after the items before it were given; a ``StopIteration``
    of ``prepare`` is raised as a ``RuntimeError`` from it, so that no loop takes it as its end. ``next()`` after
    the last item raises ``IndexError``, never ``StopIteration``. ``close()`` cancels the work that did not start and
    waits for the work that did. With ``workers=0`` each item is prepared by its ``next()``, in the calling thread.
    """

    def __init__(self, prepare, items, workers=None):
        self._prepare = prepare
        self._items = deque(items)
        self._workers = default_workers() if workers is None else workers
        self._pool = ThreadPoolExecutor(self._workers, thread_name_prefix='ahead') if self._workers > 0 else None
        self._waiting = deque()
        self._fill()

    def _fill(self):
        while self._pool is not None and self._items and len(self._waiting) <= self._workers:
            self._waiting.append(self._pool.submit(self._prepare, self._items.popleft()))

    def next(self):
        if self._pool is None:
            if not self._items:
                raise IndexError('all prepared items are taken')
            return _without_stop(self._prepare, self._items.popleft())
        if not self._waiting:
            raise IndexError('all prepared items are taken')
        waiting = self._waiting.popleft()
        try:
            prepared = _without_stop(waiting.result)
        except BaseException:
            self.close()
            raise
        self._fill()
        return prepared

    def close(self):
        self._items.clear()
        while self._waiting:
            self._waiting.popleft().cancel()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


def _without_stop(function, *args):
    try:
        return function(*args)
    except StopIteration as stop:
        raise RuntimeError(f'the preparation of an item raised StopIteration: {stop!r}') from stop
