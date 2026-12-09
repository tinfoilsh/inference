"""KnowLine frontend contracts. No model weights or fake inference engine.

The small real tokenizer covers control flow in every image build. Set
TINFOIL_KNOWLINE_MODEL_DIR for additional exact-release-tokenizer parity tests.
"""
import concurrent.futures
import hashlib
import importlib
import os
from pathlib import Path
import string
import sys
from types import SimpleNamespace
import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from vllm.entrypoints.openai.decisions.adapters import make_answer, make_read_question
from vllm.entrypoints.openai.decisions.knowline import KnowLineStrategy, native_question
from vllm.entrypoints.openai.decisions import knowline_format as fmt
from vllm.entrypoints.openai.decisions.protocol import DecisionRequest
from vllm.entrypoints.openai.decisions.question_types import StructuredDecisionError
from vllm.entrypoints.openai.decisions.strategies import NextTokenStrategy, select_read_strategy

BASE = {"model": "decision", "input": "Parcel delivered.", "questions": [
    {"type": "predicate", "name": "delivered", "instructions": "Delivered?"}]}


def small_tokenizer():
    vocab = {word: i for i, word in enumerate(["[UNK]", "[BOS]", "[EOS]", "token", *string.ascii_uppercase])}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                        bos_token="[BOS]", eos_token="[EOS]")
    tokenizer.chat_template = ("{{ bos_token }}{% for message in messages %}{{ message['role'] }}: "
                               "{{ message['content'] }}{{ eos_token }}{% endfor %}"
                               "{% if add_generation_prompt %}assistant: {% endif %}")
    return tokenizer


class KnowLineDecisionsTests(unittest.TestCase):
    def test_selection_requires_explicit_server_marker_and_right_architecture(self):
        # Metadata-only dispatch test, not a model or an inference-engine substitute.
        config = SimpleNamespace(architecture="Qwen3_5MoeForConditionalGeneration",
                                 hf_config=SimpleNamespace(tinfoil_decision_strategy="knowline"),
                                 logprobs_mode="raw_logprobs")
        self.assertIs(select_read_strategy(config, ["generate"]), KnowLineStrategy)
        for architecture, marker in [("Qwen3_5MoeForConditionalGeneration", "unknown"),
                                     ("Qwen3ForCausalLM", "knowline")]:
            config.architecture = architecture
            config.hf_config.tinfoil_decision_strategy = marker
            with self.subTest(architecture=architecture, marker=marker), self.assertRaises(ValueError):
                select_read_strategy(config, ["generate"])
        config.architecture = "Qwen3_5MoeForConditionalGeneration"
        config.hf_config.tinfoil_decision_strategy = None
        self.assertIs(select_read_strategy(config, ["generate"]), NextTokenStrategy)

    def test_optional_boolean_is_strict_and_not_global_state(self):
        self.assertFalse(DecisionRequest.model_validate(BASE).read_twice)
        for value in [True, False]:
            request = DecisionRequest.model_validate({**BASE, "read_twice": value})
            strategy = object.__new__(KnowLineStrategy)
            self.assertEqual(strategy.request_read_kwargs(read_twice=request.read_twice), {"read_twice": value})
        for value in [None, 0, 1, "true", "false", [], {}]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                DecisionRequest.model_validate({**BASE, "read_twice": value})
        other = object.__new__(NextTokenStrategy)
        self.assertEqual(other.request_read_kwargs(read_twice=False), {})
        with self.assertRaises(StructuredDecisionError):other.request_read_kwargs(read_twice=True)

    def test_predicate_uses_native_yes_first_and_keeps_true_probability(self):
        question = DecisionRequest.model_validate(BASE).questions[0]
        read = make_read_question(0, question)
        native = native_question(read)
        self.assertEqual(native["type"], "noul")
        self.assertEqual(native["criteria"], {"true": "yes", "false": "no"})
        self.assertEqual(make_answer(question, [.9, .1], 1.0).probability, .9)

    def test_choice_types_descriptions_and_score_mean_remain_public_contract(self):
        request = DecisionRequest.model_validate({**BASE, "questions": [
            {"type": "choice", "instructions": "Pick", "choices": [{"value": True}, {"value": "true", "description": "literal string"}]},
            {"type": "score", "instructions": "Rate", "levels": [{"label": "low"}, {"label": "high", "description": "serious"}]}]})
        choice, score = [native_question(make_read_question(i, q)) for i, q in enumerate(request.questions)]
        self.assertEqual(choice["criteria"], {"true": None, '"true"': "literal string"})
        self.assertEqual(score["criteria"], ["low", "high: serious"])
        answer = make_answer(request.questions[0], [.1, .9], 1.0)
        self.assertEqual(answer.choice, "true")
        self.assertIs(type(answer.choice), str)
        self.assertEqual(answer.confidence, .9)
        self.assertEqual(make_answer(request.questions[1], [.2, .8], 1.0).score, .8)

    def test_score_duplicate_labels_preserve_distinct_positions(self):
        request = DecisionRequest.model_validate({**BASE, "questions": [{"type": "score", "instructions": "Rate", "levels": [{"label": "same"}, {"label": "same"}]}]})
        native = native_question(make_read_question(0, request.questions[0]))
        self.assertEqual(fmt.options_of(native), (["0", "1"], ["0: same", "1: same"]))
        self.assertEqual(make_answer(request.questions[0], [.2, .8], 1.0).score, .8)

    def test_real_tokenizer_exact_cutoff_and_concurrent_layouts(self):
        tokenizer = small_tokenizer()
        question = {"q": {"type": "noul", "instructions": "Delivered?"}}
        def render(count, enabled):
            return fmt.render_request({"state": "token " * count, "questions": question}, tokenizer,
                                      fmt.Layout(read_twice=enabled), labels=["A", "B"])
        count = 3000 - render(10, True)["once_tokens"] + 10
        at = render(count, True)
        over = render(count + 1, True)
        self.assertEqual(at["once_tokens"], 3000)
        self.assertTrue(at["twice"])
        self.assertEqual(over["once_tokens"], 3001)
        self.assertFalse(over["twice"])
        self.assertEqual(over["prompts"], render(count + 1, False)["prompts"])
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda enabled: render(10, enabled), [False, True] * 8))
        self.assertEqual([row["twice"] for row in results], [False, True] * 8)


@unittest.skipUnless(os.environ.get("TINFOIL_KNOWLINE_MODEL_DIR"), "additional release-tokenizer parity gate; enabled in the owned lab")
class ReleaseTokenizerParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.model = Path(os.environ["TINFOIL_KNOWLINE_MODEL_DIR"])
        expected = {"knowline_server.py": "ad922e7d2d717a6b9b936983ff5e5d69534edc593ed54b58732dc8ff60baa67e",
                    "knowline_layout.py": "aa0fb35619f4883edd6c3bd1cc6dc259f41f082cfe0471e586c60d783da2af9d"}
        for name, digest in expected.items():
            assert hashlib.sha256((cls.model/name).read_bytes()).hexdigest() == digest
        sys.path.insert(0, str(cls.model))
        cls.reference = importlib.import_module("knowline_layout")
        cls.tokenizer = AutoTokenizer.from_pretrained(str(cls.model), local_files_only=True)

    def test_byte_and_token_identical_to_pinned_release(self):
        questions = {"p": {"type": "noul", "instructions": "Was it delivered?"},
                     "c": {"type": "choice", "instructions": "Which city?", "criteria": {"lisbon": "Lisbon", "paris": "Paris"}},
                     "s": {"type": "score", "instructions": "Rate", "criteria": ["not delivered", "delivered"]}}
        for state in ["Parcel delivered in Lisbon.", "Public lab material. " * 1000]:
            for enabled in [False, True]:
                with self.subTest(long=len(state)>100, enabled=enabled):
                    body = {"state": state, "questions": questions}
                    got = fmt.render_request(body, self.tokenizer, fmt.Layout(read_twice=enabled))
                    want = self.reference.render_request(body, self.tokenizer, self.reference.Layout(read_twice=enabled))
                    self.assertEqual(got, want)
                    for key in questions:
                        self.assertEqual(self.tokenizer.encode(got["prompts"][key][0][0]),
                                         self.tokenizer.encode(want["prompts"][key][0][0]))


if __name__ == "__main__":
    unittest.main()
