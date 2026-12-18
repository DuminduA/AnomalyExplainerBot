"""Tests for chat/conversations.py against an in-memory MongoDB (needs: pip install mongomock)."""
import unittest

import mongoengine

try:
    import mongomock
except ImportError:  # pragma: no cover
    mongomock = None

from chat import conversations
from chat.models import ChatHistory

RESULTS = {
    "message": "Analysis done. 1 of 2 blocks are anomalous. Click Explain on a line to ask about it.",
    "summary": {"lines": 10, "blocks": 2, "anomalous_blocks": 1, "not_classified": 0},
    "blocks": [{"block_id": "blk_1", "anomalous": True, "pairs": []}],
    "not_classified": [],
}
HISTORY = [
    {"role": "user", "content": "masked log"},
    {"role": "bot", "content": "Block 1: report"},
]


@unittest.skipIf(mongomock is None, "mongomock is not installed")
class ConversationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mongoengine.disconnect()
        mongoengine.connect("conversations-test", mongo_client_class=mongomock.MongoClient)

    @classmethod
    def tearDownClass(cls):
        mongoengine.disconnect()

    def setUp(self):
        ChatHistory.drop_collection()

    def test_start_saves_results_history_and_upload_message_as_first_display_message(self):
        conversations.start(7, "af-1", "hdfs_demo.csv", HISTORY, RESULTS)

        saved = ChatHistory.objects.get(anomaly_finder_id="af-1")
        self.assertEqual(saved.user, "7")
        self.assertEqual(saved.file_name, "hdfs_demo.csv")
        self.assertEqual(saved.messages, HISTORY)
        self.assertEqual(saved.display, [{"sender": "bot", "text": RESULTS["message"]}])
        self.assertEqual(saved.results, RESULTS)

    def test_add_turn_appends_question_and_answer_and_replaces_history(self):
        conversations.start(7, "af-1", "f.csv", HISTORY, RESULTS)
        new_history = HISTORY + [{"role": "user", "content": "[About block 1: x] Why?"}, {"role": "bot", "content": "Because"}]

        conversations.add_turn(7, "af-1", new_history, "Why?", "Because")

        saved = ChatHistory.objects.get(anomaly_finder_id="af-1")
        self.assertEqual(saved.messages, new_history)
        self.assertEqual(saved.display[1:], [{"sender": "user", "text": "Why?"}, {"sender": "bot", "text": "Because"}])

    def test_add_turn_returns_none_when_no_conversation_is_saved(self):
        self.assertIsNone(conversations.add_turn(7, "missing", HISTORY, "q", "a"))

    def test_add_turn_returns_none_when_conversation_belongs_to_other_user(self):
        conversations.start(7, "af-1", "f.csv", HISTORY, RESULTS)

        self.assertIsNone(conversations.add_turn(8, "af-1", HISTORY, "q", "a"))
        self.assertEqual(len(ChatHistory.objects.get(anomaly_finder_id="af-1").display), 1)

    def test_clear_empties_messages_and_display_and_keeps_results(self):
        conversations.start(7, "af-1", "f.csv", HISTORY, RESULTS)

        conversations.clear(7, "af-1")

        saved = ChatHistory.objects.get(anomaly_finder_id="af-1")
        self.assertEqual((saved.messages, saved.display, saved.results), ([], [], RESULTS))

    def test_list_for_user_returns_only_own_conversations_with_block_counts(self):
        mine = conversations.start(7, "af-1", "mine.csv", HISTORY, RESULTS)
        conversations.start(8, "af-2", "other.csv", HISTORY, RESULTS)

        items = conversations.list_for_user(7)

        self.assertEqual(items, [{
            "id": str(mine.id),
            "file_name": "mine.csv",
            "date": mine.date.isoformat(timespec="minutes"),
            "blocks": 2,
            "anomalous_blocks": 1,
        }])

    def test_list_for_user_skips_documents_without_results(self):
        ChatHistory(user="7", anomaly_finder_id="old").save()

        self.assertEqual(conversations.list_for_user(7), [])

    def test_load_returns_plain_data_for_own_conversation(self):
        saved = conversations.start(7, "af-1", "f.csv", HISTORY, RESULTS)

        loaded = conversations.load(7, str(saved.id))

        self.assertEqual(loaded, {
            "anomaly_finder_id": "af-1",
            "file_name": "f.csv",
            "messages": HISTORY,
            "display": [{"sender": "bot", "text": RESULTS["message"]}],
            "results": RESULTS,
        })
        self.assertIs(type(loaded["results"]), dict)

    def test_load_returns_none_for_other_users_conversation(self):
        saved = conversations.start(7, "af-1", "f.csv", HISTORY, RESULTS)

        self.assertIsNone(conversations.load(8, str(saved.id)))

    def test_load_returns_none_for_invalid_id(self):
        self.assertIsNone(conversations.load(7, "not-an-id"))

    def test_load_returns_none_for_missing_id(self):
        self.assertIsNone(conversations.load(7, None))


if __name__ == "__main__":
    unittest.main()
