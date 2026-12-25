import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bankchat_ai.app.gradio_app import respond
from bankchat_ai.config import CONFIGS_PATH, ROOT
from bankchat_ai.evaluation import evaluate
from bankchat_ai.inference import predict, vllm_backend
from bankchat_ai.utils import load_yaml_config


class InferenceTests(unittest.TestCase):
    @patch.object(vllm_backend, "urlopen")
    def test_streamed_text(self, urlopen):
        urlopen.return_value = BytesIO(
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"there"}}]}\n\n'
            b'data: [DONE]\n\n'
        )
        pieces = vllm_backend.stream_chat([{"role": "user", "content": "Hello"}], 96)
        self.assertEqual(list(pieces), ["Hello ", "there"])
        self.assertTrue(json.loads(urlopen.call_args.args[0].data)["stream"])

    def test_invalid_prompts(self):
        for message in (None, "  ", "x" * 2049):
            with self.subTest(message=str(message)[:10]), self.assertRaises(ValueError):
                respond(message, [])

    @patch.object(predict, "_MODEL_CACHE", None)
    @patch.object(predict, "generate_response", return_value="ok")
    @patch.object(predict, "load_model", return_value=(None, None))
    def test_cache_switch(self, load, generate):
        for directory in ("one", "one", "two", None):
            predict.predict("Balance?", adapter_path=directory, use_adapter=directory is not None)
        self.assertEqual(load.call_count, 3)
        self.assertEqual(generate.call_count, 4)
        self.assertIsNone(load.call_args.kwargs["adapter_path"])

    @patch.object(vllm_backend, "urlopen")
    def test_history_and_retry(self, urlopen):
        urlopen.side_effect = [
            vllm_backend.ContextLimitError(),
            BytesIO(b'{"choices":[{"message":{"content":" Done "}}]}'),
        ]
        history = [
            {"role": "system", "content": "ignored"},
            {"role": "user", "content": "My card"},
            {"role": "assistant", "content": "How can I help?"},
        ]
        self.assertEqual(respond("How do I activate it?", history), "Done")
        before, after = [json.loads(call.args[0].data)["messages"] for call in urlopen.call_args_list]
        self.assertEqual(before[1:3], history[1:])
        self.assertEqual(after, [before[0], before[-1]])
        self.assertEqual(after[0]["role"], "system")

    @patch.object(vllm_backend, "urlopen")
    def test_api_failures(self, urlopen):
        urlopen.side_effect = [TimeoutError(), BytesIO(b"{}"), BytesIO(b'{"choices":[]}')]
        for _ in range(3):
            with self.assertRaises(RuntimeError):
                predict.predict("Card?", backend="vllm")

    def test_collection_prompt(self):
        path = ROOT / "postman/BankChat.postman_collection.json"
        collection = json.loads(path.read_text(encoding="utf-8"))
        variables = {item["key"]: item["value"] for item in collection["variable"]}
        dataset = load_yaml_config(CONFIGS_PATH / "dataset_config.yaml")
        self.assertEqual(variables["systemPrompt"], dataset["system_prompt"])


class EvaluationTests(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(evaluate.token_f1("Card card", "card lost"), 0.5)
        self.assertEqual(evaluate.token_f1("", ""), 0)
        self.assertEqual(evaluate.average_length([{"answer": "one two"}, {"answer": ""}]), 1)

    def test_comparison(self):
        with TemporaryDirectory() as tmp, patch.object(evaluate, "OUTPUT", Path(tmp)):
            item = {"question": "Card?", "reference": "Block it", "answer": ""}
            baseline = Path(tmp) / "baseline_responses.jsonl"
            tuned = Path(tmp) / "finetuned_responses.jsonl"
            baseline.write_text(json.dumps(item), encoding="utf-8")
            item["answer"] = "Block it"
            tuned.write_text(json.dumps(item), encoding="utf-8")
            evaluate.compare("finetuned", 10)
            report = (Path(tmp) / "comparison.md").read_text(encoding="utf-8")
            self.assertIn("100.0% | 1.0000", report)
            item["question"] = "Transfer?"
            tuned.write_text(json.dumps(item), encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate.compare("finetuned", 10)
