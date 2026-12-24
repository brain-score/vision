import threading
import time

import pytest

from brainscore_vision.model_helpers.activations._ahead import Ahead, default_workers


class BatchError(Exception):
    pass


def take_all(ahead, count):
    return [ahead.next() for _ in range(count)]


@pytest.mark.parametrize('workers', [0, 1, 3, 8])
def test_order_of_the_items(workers):
    def prepare(item):
        time.sleep(0.001 * ((7 * item) % 5))    # the items end out of order
        return item * 10
    with Ahead(prepare, range(20), workers=workers) as ahead:
        assert take_all(ahead, 20) == [item * 10 for item in range(20)]


@pytest.mark.parametrize('workers', [0, 2])
def test_error_at_its_item_with_its_type(workers):
    def prepare(item):
        if item == 3:
            raise BatchError(f'item {item}')
        return item
    ahead = Ahead(prepare, range(6), workers=workers)
    assert take_all(ahead, 3) == [0, 1, 2]
    with pytest.raises(BatchError, match='item 3'):
        ahead.next()
    ahead.close()


@pytest.mark.parametrize('workers', [0, 1])
def test_a_stop_iteration_of_prepare_is_a_runtime_error(workers):
    def prepare(item):
        if item == 1:
            raise StopIteration('inside prepare')
        return item
    with Ahead(prepare, [0, 1], workers=workers) as ahead:
        assert ahead.next() == 0
        with pytest.raises(RuntimeError, match='StopIteration') as raised:
            ahead.next()
    assert isinstance(raised.value.__cause__, StopIteration)


@pytest.mark.parametrize('workers', [0, 2])
def test_the_end_is_not_stop_iteration(workers):
    with Ahead(lambda item: item, [1, 2], workers=workers) as ahead:
        assert take_all(ahead, 2) == [1, 2]
        with pytest.raises(IndexError):
            ahead.next()


def test_at_most_workers_plus_one_wait():
    started, gate = [], threading.Event()

    def prepare(item):
        started.append(item)
        gate.wait(5)
        return item
    ahead = Ahead(prepare, range(10), workers=2)
    time.sleep(0.05)
    assert len(ahead._waiting) == 3
    gate.set()
    assert take_all(ahead, 10) == list(range(10))
    assert sorted(started) == list(range(10))
    ahead.close()


def test_close_cancels_the_work_that_did_not_start():
    started, gate = [], threading.Event()

    def prepare(item):
        started.append(item)
        gate.wait(5)
        return item
    ahead = Ahead(prepare, range(50), workers=2)
    time.sleep(0.05)
    gate.set()
    ahead.close()
    assert len(started) <= 3
    with pytest.raises(IndexError):
        ahead.next()


def test_nested_use_has_its_own_items():
    def inner(item):
        with Ahead(lambda part: (item, part), range(3), workers=2) as ahead:
            return take_all(ahead, 3)
    with Ahead(inner, range(4), workers=2) as ahead:
        assert take_all(ahead, 4) == [[(item, part) for part in range(3)] for item in range(4)]


def test_zero_workers_prepare_in_the_calling_thread():
    threads = []
    with Ahead(lambda item: threads.append(threading.get_ident()), range(3), workers=0) as ahead:
        assert threads == []
        take_all(ahead, 3)
    assert threads == [threading.get_ident()] * 3


def test_default_workers():
    assert 1 <= default_workers() <= 8
