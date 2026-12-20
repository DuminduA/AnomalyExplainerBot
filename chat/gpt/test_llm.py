import unittest

from chat.gpt.llm import chat_model_kwargs


class ChatModelKwargsTests(unittest.TestCase):
    def test_chat_model_kwargs_leaves_out_temperature_and_reasoning_effort_when_not_set(self):
        self.assertEqual(chat_model_kwargs("gpt-6-luna", "key"), {"model": "gpt-6-luna", "api_key": "key"})

    def test_chat_model_kwargs_sends_temperature_0_when_set_to_0(self):
        self.assertEqual(chat_model_kwargs("gpt-4o", "key", temperature=0.0),
                         {"model": "gpt-4o", "api_key": "key", "temperature": 0.0})

    def test_chat_model_kwargs_sends_reasoning_effort_when_set(self):
        self.assertEqual(chat_model_kwargs("gpt-6-luna", "key", reasoning_effort="low"),
                         {"model": "gpt-6-luna", "api_key": "key", "reasoning_effort": "low"})


if __name__ == "__main__":
    unittest.main()
