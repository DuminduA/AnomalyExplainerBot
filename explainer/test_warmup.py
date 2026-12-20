import threading
import time
import unittest

from explainer import warmup


class FakeStore:
    """A cache with a slow compute, counting how often compute runs."""
    def __init__(self, seconds=0.3):
        self.value, self.calls, self.seconds = None, 0, seconds
        self.started = threading.Event()

    def get(self):
        return self.value

    def compute(self):
        self.calls += 1
        self.started.set()
        time.sleep(self.seconds)
        self.value = "attributions"
        return self.value


def wait_for_jobs(session):
    job = warmup._session_jobs.get(session)
    if job:
        job[1].join(5)


class OncePerKeyTests(unittest.TestCase):
    def test_once_per_key_returns_cached_value_without_computing(self):
        store = FakeStore()
        store.value = "cached"

        result = warmup.once_per_key("k-cached", store.get, store.compute)

        self.assertEqual((result, store.calls), ("cached", 0))

    def test_once_per_key_computes_once_when_two_threads_ask_at_the_same_time(self):
        store = FakeStore()
        results = []
        threads = [threading.Thread(target=lambda: results.append(warmup.once_per_key("k-twice", store.get, store.compute)))
                   for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)

        self.assertEqual((results, store.calls), (["attributions", "attributions"], 1))


class WarmTests(unittest.TestCase):
    def test_warm_returns_cached_when_attributions_exist(self):
        store = FakeStore()
        store.value = "done"

        self.assertEqual(warmup.warm("s-cached", "k1", store.get, store.compute), "cached")
        self.assertEqual(store.calls, 0)

    def test_warm_returns_started_and_computes_in_background(self):
        store = FakeStore()

        status = warmup.warm("s-start", "k-start", store.get, store.compute)
        wait_for_jobs("s-start")

        self.assertEqual((status, store.value, store.calls), ("started", "attributions", 1))

    def test_warm_returns_running_when_same_pair_is_already_warming(self):
        store = FakeStore()
        warmup.warm("s-same", "k-same", store.get, store.compute)
        store.started.wait(2)

        status = warmup.warm("s-same", "k-same", store.get, store.compute)
        wait_for_jobs("s-same")

        self.assertEqual((status, store.calls), ("running", 1))

    def test_warm_returns_busy_and_skips_other_pair_while_session_job_runs(self):
        first, second = FakeStore(), FakeStore()
        warmup.warm("s-busy", "k-first", first.get, first.compute)
        first.started.wait(2)

        status = warmup.warm("s-busy", "k-second", second.get, second.compute)
        wait_for_jobs("s-busy")

        self.assertEqual((status, second.calls), ("busy", 0))

    def test_warm_lets_other_sessions_start_their_own_job(self):
        first, second = FakeStore(), FakeStore()
        warmup.warm("s-a", "k-a", first.get, first.compute)

        status = warmup.warm("s-b", "k-b", second.get, second.compute)
        wait_for_jobs("s-a")
        wait_for_jobs("s-b")

        self.assertEqual((status, second.calls), ("started", 1))

    def test_get_while_warming_waits_and_does_not_compute_again(self):
        store = FakeStore()
        warmup.warm("s-wait", "k-wait", store.get, store.compute)
        store.started.wait(2)

        result = warmup.once_per_key("k-wait", store.get, store.compute)

        self.assertEqual((result, store.calls), ("attributions", 1))


if __name__ == "__main__":
    unittest.main()
