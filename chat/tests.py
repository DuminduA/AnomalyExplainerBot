import unittest

from chat.history import trim_history


def turn(i):
    return [{"role": "user", "content": f"q{i}"}, {"role": "bot", "content": f"a{i}"}]


CONTEXT = [
    {"role": "user", "content": "masked log", "context": True},
    {"role": "bot", "content": "block reports", "context": True},
]


class TrimHistoryTests(unittest.TestCase):
    def test_trim_history_keeps_context_and_last_two_turns_when_max_turns_is_2(self):
        history = CONTEXT + turn(1) + turn(2) + turn(3)

        result = trim_history(history, 2)

        self.assertEqual(result, CONTEXT + turn(2) + turn(3))

    def test_trim_history_returns_whole_history_when_shorter_than_max_turns(self):
        history = CONTEXT + turn(1)

        result = trim_history(history, 6)

        self.assertEqual(result, CONTEXT + turn(1))

    def test_trim_history_returns_only_context_when_max_turns_is_0(self):
        history = CONTEXT + turn(1) + turn(2)

        result = trim_history(history, 0)

        self.assertEqual(result, CONTEXT)

    def test_trim_history_keeps_last_turns_when_history_has_no_context(self):
        history = turn(1) + turn(2) + turn(3)

        result = trim_history(history, 1)

        self.assertEqual(result, turn(3))

    def test_trim_history_returns_empty_list_for_empty_history(self):
        self.assertEqual(trim_history([], 6), [])


if __name__ == "__main__":
    unittest.main()
