import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import llm
from notes import Page


def _fake_response(text: str, prompt_tokens: int | None = 1000, completion_tokens: int | None = 200):
    usage = None
    if prompt_tokens is not None or completion_tokens is not None:
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=usage,
    )


def _read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class LoadSettingsTest(unittest.TestCase):
    def _env(self, **values: str) -> dict[str, str]:
        return {key: value for key, value in values.items()}

    def test_valid_settings(self) -> None:
        env = {
            "LLM_MODEL": "gemini/gemini-2.5-flash-lite",
            "INPUT_PRICE": "0.1",
            "OUTPUT_PRICE": "0.4",
        }
        with patch.object(llm, "load_dotenv"), patch.dict(os.environ, env, clear=True):
            settings = llm.load_settings()
        self.assertEqual(settings.model, "gemini/gemini-2.5-flash-lite")
        self.assertEqual(settings.input_price, 0.1)
        self.assertEqual(settings.output_price, 0.4)

    def test_missing_model_raises_config_error(self) -> None:
        with patch.object(llm, "load_dotenv"), patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(llm.ConfigError) as ctx:
                llm.load_settings()
        self.assertIn("LLM_MODEL", str(ctx.exception))

    def test_model_needs_provider_prefix(self) -> None:
        env = {"LLM_MODEL": "gpt-4o-mini", "INPUT_PRICE": "1", "OUTPUT_PRICE": "1"}
        with patch.object(llm, "load_dotenv"), patch.dict(os.environ, env, clear=True):
            with self.assertRaises(llm.ConfigError):
                llm.load_settings()

    def test_bad_price_raises_config_error(self) -> None:
        for bad in ("abc", "-1", "", "nan"):
            env = {"LLM_MODEL": "groq/llama", "INPUT_PRICE": bad, "OUTPUT_PRICE": "1"}
            with patch.object(llm, "load_dotenv"), patch.dict(os.environ, env, clear=True):
                with self.assertRaises(llm.ConfigError) as ctx:
                    llm.load_settings()
            self.assertIn("INPUT_PRICE", str(ctx.exception))


class CostTest(unittest.TestCase):
    def test_calculate_usage(self) -> None:
        settings = llm.Settings(model="p/m", input_price=2.0, output_price=8.0)
        usage = llm.calculate_usage(500_000, 250_000, settings)
        self.assertAlmostEqual(usage.input_cost, 1.0)
        self.assertAlmostEqual(usage.output_cost, 2.0)
        self.assertAlmostEqual(usage.total_cost, 3.0)


class AnswerQuestionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmp.name) / "logs.jsonl"
        self.settings = llm.Settings(
            model="gemini/test-model",
            input_price=1.0,
            output_price=2.0,
            log_path=self.log_path,
        )
        self.pages = [Page(number=2, text="Fundamental rights are in Part Three.")]

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_answer_logs_tokens_cost_and_caps_history(self) -> None:
        history = []
        for index in range(7):
            history.append({"role": "user", "content": f"question {index}"})
            history.append({"role": "assistant", "content": f"answer {index}"})
        captured: dict = {}

        def fake_completion(**kwargs):
            captured.update(kwargs)
            return _fake_response("Right to equality (Page 2).", 1000, 200)

        with patch.object(llm.litellm, "completion", side_effect=fake_completion):
            result = llm.answer_question(
                self.settings,
                question="What are fundamental rights?",
                pages=self.pages,
                history=history,
                note_name="civics.pdf",
                message_id="msg123",
            )

        self.assertEqual(result.text, "Right to equality (Page 2).")
        self.assertEqual(result.message_id, "msg123")
        self.assertAlmostEqual(result.usage.total_cost, 0.0014)
        # Call settings.
        self.assertEqual(captured["model"], "gemini/test-model")
        self.assertEqual(captured["max_tokens"], llm.DEFAULT_MAX_ANSWER_TOKENS)
        self.assertEqual(captured["temperature"], 0.2)
        messages = captured["messages"]
        # system + 8 history messages (4 exchanges) + current user question
        self.assertEqual(len(messages), 1 + 8 + 1)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("[Page 2]", messages[0]["content"])
        self.assertIn("study material", messages[0]["content"].lower())
        self.assertEqual(messages[1]["content"], "question 3")
        self.assertEqual(messages[-1], {"role": "user", "content": "What are fundamental rights?"})

        events = _read_log(self.log_path)
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event["type"], "answer")
        self.assertTrue(event["ok"])
        self.assertEqual(event["message_id"], "msg123")
        self.assertEqual(event["note"], "civics.pdf")
        self.assertEqual(event["model"], "gemini/test-model")
        self.assertEqual(event["input_tokens"], 1000)
        self.assertEqual(event["output_tokens"], 200)
        self.assertAlmostEqual(event["input_cost"], 0.001)
        self.assertAlmostEqual(event["output_cost"], 0.0004)
        self.assertAlmostEqual(event["total_cost"], 0.0014)
        self.assertIn("latency_ms", event)
        self.assertIn("ts", event)

    def test_missing_usage_falls_back_to_estimate(self) -> None:
        with patch.object(llm.litellm, "completion", return_value=_fake_response("Some answer", None, None)):
            result = llm.answer_question(
                self.settings,
                question="Question?",
                pages=self.pages,
                history=[],
                note_name="n.pdf",
                message_id="m1",
            )
        self.assertGreater(result.usage.input_tokens, 0)
        self.assertGreater(result.usage.output_tokens, 0)
        events = _read_log(self.log_path)
        self.assertEqual(events[0]["input_tokens"], result.usage.input_tokens)

    def test_api_failure_raises_clear_error_and_logs(self) -> None:
        error = RuntimeError("AuthenticationError: invalid api key")
        with patch.object(llm.litellm, "completion", side_effect=error):
            with self.assertRaises(llm.LlmError) as ctx:
                llm.answer_question(
                    self.settings,
                    question="Question?",
                    pages=self.pages,
                    history=[],
                    note_name="n.pdf",
                    message_id="m2",
                )
        self.assertIn("API key", str(ctx.exception))
        events = _read_log(self.log_path)
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0]["ok"])
        self.assertEqual(events[0]["type"], "answer")
        self.assertIn("API key", events[0]["error"])

    def test_empty_answer_raises_and_logs_failure(self) -> None:
        with patch.object(llm.litellm, "completion", return_value=_fake_response("   ")):
            with self.assertRaises(llm.LlmError):
                llm.answer_question(
                    self.settings,
                    question="Question?",
                    pages=self.pages,
                    history=[],
                    note_name="n.pdf",
                    message_id="m3",
                )
        events = _read_log(self.log_path)
        self.assertFalse(events[0]["ok"])

    def test_no_pages_raises_without_calling_model(self) -> None:
        with patch.object(llm.litellm, "completion") as mocked:
            with self.assertRaises(llm.LlmError):
                llm.answer_question(
                    self.settings,
                    question="Question?",
                    pages=[],
                    history=[],
                    note_name="n.pdf",
                    message_id="m4",
                )
        mocked.assert_not_called()
        self.assertEqual(_read_log(self.log_path), [])


class SearchQueryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmp.name) / "logs.jsonl"
        self.settings = llm.Settings(
            model="gemini/test-model",
            input_price=1.0,
            output_price=2.0,
            log_path=self.log_path,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_make_search_query_cleans_and_logs(self) -> None:
        history = []
        for index in range(5):
            history.append({"role": "user", "content": f"q{index}"})
            history.append({"role": "assistant", "content": f"a{index}"})
        captured: dict = {}

        def fake_completion(**kwargs):
            captured.update(kwargs)
            return _fake_response("Search query: मौलिक हक कानुन\n", 120, 10)

        with patch.object(llm.litellm, "completion", side_effect=fake_completion):
            result = llm.make_search_query(
                self.settings,
                question="yo k ho?",
                history=history,
                note_name="civics.pdf",
                message_id="m5",
            )

        self.assertEqual(result.query, "मौलिक हक कानुन")
        self.assertAlmostEqual(result.usage.total_cost, (120 * 1.0 + 10 * 2.0) / 1_000_000)
        self.assertEqual(captured["max_tokens"], llm.QUERY_MAX_TOKENS)
        self.assertEqual(captured["temperature"], 0.0)
        self.assertIn("Devanagari Nepali", captured["messages"][0]["content"])
        # system + last 2 exchanges (4 messages) + question
        self.assertEqual(len(captured["messages"]), 1 + 4 + 1)
        self.assertEqual(captured["messages"][1]["content"], "q3")
        events = _read_log(self.log_path)
        self.assertEqual(events[0]["type"], "search_query")
        self.assertEqual(events[0]["message_id"], "m5")

    def test_make_search_query_uses_english_for_english_note(self) -> None:
        captured: dict = {}

        def fake_completion(**kwargs):
            captured.update(kwargs)
            return _fake_response("lesson planning steps", 100, 10)

        with patch.object(llm.litellm, "completion", side_effect=fake_completion):
            result = llm.make_search_query(
                self.settings,
                question="lesson planning ko steps k ho?",
                history=[],
                note_name="teaching.pdf",
                message_id="m6",
                note_script="latin",
            )
        self.assertEqual(result.query, "lesson planning steps")
        system_prompt = captured["messages"][0]["content"]
        self.assertIn("Search-query language: English", system_prompt)
        self.assertNotIn("Search-query language: Devanagari Nepali", system_prompt)


class FeedbackTest(unittest.TestCase):
    def test_log_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "logs.jsonl"
            settings = llm.Settings(
                model="p/m", input_price=1.0, output_price=1.0, log_path=log_path
            )
            llm.log_feedback(settings, message_id="m1", note_name="n.pdf", rating="helpful")
            llm.log_feedback(settings, message_id="m2", note_name="n.pdf", rating="not_helpful")
            events = _read_log(log_path)
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]["type"], "feedback")
            self.assertEqual(events[0]["rating"], "helpful")
            self.assertEqual(events[1]["rating"], "not_helpful")
            self.assertEqual(events[0]["message_id"], "m1")

    def test_log_feedback_rejects_unknown_rating(self) -> None:
        settings = llm.Settings(model="p/m", input_price=1.0, output_price=1.0)
        with self.assertRaises(ValueError):
            llm.log_feedback(settings, message_id="m1", note_name="n.pdf", rating="meh")


if __name__ == "__main__":
    unittest.main()
