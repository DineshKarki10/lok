import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import llm

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")


def _fake_response(text: str, prompt_tokens: int, completion_tokens: int):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
    )


def _read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class AppFlowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmp.name) / "logs.jsonl"
        self.env = {
            "LLM_MODEL": "test/model",
            "INPUT_PRICE": "0.33",
            "OUTPUT_PRICE": "0.71",
            "LOG_PATH": str(self.log_path),
        }
        self.calls: list[dict] = []

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _fake_completion(self, **kwargs):
        self.calls.append(kwargs)
        system = kwargs["messages"][0]["content"]
        user = kwargs["messages"][-1]["content"]
        if "create short search queries" in system:
            return _fake_response("पाठ योजना चरणहरू", 200, 20)
        if "FIFA" in user:
            return _fake_response("The selected note does not cover this. Ask your teacher.", 1000, 100)
        return _fake_response("यो उत्तर नोटबाट हो। (पृष्ठ 2)", 1000, 100)

    @staticmethod
    def _selectbox(at: AppTest, label: str):
        return [box for box in at.selectbox if box.label == label][0]

    def test_full_demo_flow_with_mocked_model(self) -> None:
        with patch.dict(os.environ, self.env, clear=False), patch(
            "litellm.completion", side_effect=self._fake_completion
        ):
            at = AppTest.from_file(APP, default_timeout=30)
            at.run()
            self.assertEqual(list(at.exception), [])

            self._selectbox(at, "Course").select("loksewa").run()
            self._selectbox(at, "Note").select("samvidhan-basic.pdf").run()
            self.assertEqual(list(at.exception), [])
            captions = [caption.value for caption in at.caption]
            self.assertTrue(any("short note: sent whole" in c for c in captions))
            self.assertTrue(any("4 of 4 pages readable" in c for c in captions))
            self.assertFalse(at.chat_input[0].disabled)

            # First question: cost appears in the sidebar and feedback buttons show up.
            at.chat_input[0].set_value("मौलिक हक भनेको के हो?").run()
            self.assertEqual(list(at.exception), [])
            markdown = [item.value for item in at.markdown]
            self.assertIn("यो उत्तर नोटबाट हो। (पृष्ठ 2)", markdown)
            self.assertIn("### $0.000401", markdown)
            self.assertTrue(any(b.label == "👍 Helpful" for b in at.button))

            # Helpful click is logged once and buttons disappear for that answer.
            [b for b in at.button if b.label == "👍 Helpful"][0].click().run()
            self.assertEqual(list(at.exception), [])
            self.assertIn("👍 Marked as helpful", [c.value for c in at.caption])
            self.assertEqual([b.label for b in at.button], [])
            events = _read_log(self.log_path)
            self.assertEqual([e["type"] for e in events], ["answer", "feedback"])
            self.assertEqual(events[1]["rating"], "helpful")

            # Follow-up on a short note does not trigger a search-query call.
            at.chat_input[0].set_value("samānatāko hak kun dharāmā cha?").run()
            self.assertEqual(len(self.calls), 2)

            # Switching to the scanned demo warns, starts a new chat, resets cost.
            self._selectbox(at, "Note").select("loksewa-scanned-demo.pdf").run()
            warnings = [w.value for w in at.warning]
            self.assertTrue(any("Page 2" in w and "left out" in w for w in warnings))
            self.assertFalse(any("यो उत्तर" in m.value for m in at.markdown))
            self.assertIn("### $0.000000", [m.value for m in at.markdown])
            self.assertTrue(any("1 of 2 pages readable" in c.value for c in at.caption))
            self.assertFalse(at.chat_input[0].disabled)

            # Long note + romanized question: search query first, then answer.
            self._selectbox(at, "Course").select("tsc").run()
            self._selectbox(at, "Note").select("long-teaching-notes.pdf").run()
            self.assertTrue(
                any("long note: most relevant pages sent" in c.value for c in at.caption)
            )
            self.calls.clear()
            at.chat_input[0].set_value("lesson planning ko steps k ho?").run()
            self.assertEqual(list(at.exception), [])
            self.assertEqual(len(self.calls), 2)
            self.assertEqual([c["max_tokens"] for c in self.calls], [400, 700])
            self.assertIn("create short search queries", self.calls[0]["messages"][0]["content"])
            # Recombined cost: (200*0.33 + 20*0.71 + 1000*0.33 + 100*0.71)/1e6
            self.assertIn("### $0.000481", [m.value for m in at.markdown])
            events = _read_log(self.log_path)
            self.assertEqual(
                [e["type"] for e in events[-2:]], ["search_query", "answer"]
            )

    def test_missing_configuration_shows_clear_error_and_disables_chat(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch.object(
            llm, "load_dotenv", return_value=False
        ):
            at = AppTest.from_file(APP, default_timeout=30)
            at.run()
            self.assertEqual(list(at.exception), [])
            errors = [e.value for e in at.error]
            self.assertTrue(any("Configuration problem" in e for e in errors))
            self.assertTrue(any("LLM_MODEL" in e for e in errors))
            self.assertTrue(at.chat_input[0].disabled)
            # Notes can still be browsed while configuration is missing.
            self._selectbox(at, "Course").select("banking").run()
            self._selectbox(at, "Note").select("banking-basics.pdf").run()
            self.assertEqual(list(at.exception), [])
            self.assertTrue(any("3 of 3 pages readable" in c.value for c in at.caption))


if __name__ == "__main__":
    unittest.main()
