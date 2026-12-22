import contextlib
import io
import os
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


class SamplingOptionsTest(unittest.TestCase):
    def test_chatbot_omits_unset_temperature(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "OPENAI_TEMPERATURE": ""}):
            module = runpy.run_path("chapter-03-chatbot/chatbot.py")
        client = MagicMock()
        client.chat.completions.create.return_value = []
        module["stream_reply"].__globals__["client"] = client
        with contextlib.redirect_stdout(io.StringIO()):
            module["stream_reply"]([], "test-model", None, 100)
        self.assertNotIn("temperature", client.chat.completions.create.call_args.kwargs)

    def test_triage_forwards_only_requested_temperature(self):
        module = runpy.run_path("chapter-04-ticket-triage/triage_extractor.py")
        client = MagicMock()
        client.responses.parse.side_effect = RuntimeError("request captured")
        with self.assertRaises(RuntimeError):
            module["call_native_mode"](client, "test-model", "system", "user", None)
        self.assertNotIn("temperature", client.responses.parse.call_args.kwargs)
        client.responses.create.side_effect = RuntimeError("request captured")
        with self.assertRaises(RuntimeError):
            module["call_json_prompt_mode"](client, "test-model", "system", "user", 0.2)
        self.assertEqual(client.responses.create.call_args.kwargs["temperature"], 0.2)

    def test_rag_omits_unset_temperature(self):
        sys.path.insert(0, str(Path("chapter-06-portable-rag/src").resolve()))
        try:
            from rag_core.providers.openai_compatible import OpenAICompatibleChatModel
            with patch("rag_core.providers.openai_compatible.OpenAI") as factory:
                factory.return_value.chat.completions.create.return_value.choices[0].message.content = "ok"
                model = OpenAICompatibleChatModel(base_url="https://example.invalid", api_key="test", model="test")
                self.assertEqual(model.generate([]), "ok")
                self.assertNotIn("temperature", factory.return_value.chat.completions.create.call_args.kwargs)
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    unittest.main()
