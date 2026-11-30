"""Check that the detokenizer primed with the end of a prompt returns the text it returns primed with all of it."""

import random
from types import SimpleNamespace

import pytest
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from vllm.sampling_params import SamplingParams
from vllm.v1.engine import detokenizer
from vllm.v1.engine.detokenizer import FastIncrementalDetokenizer

PRIMED = detokenizer.DECODE_STREAM_PROMPT_TOKENS
PAD = "<pad>"
UNSEEN_CHARACTER = "\U0001d11e"
CORPUS = [
    "The quick brown fox jumps over the lazy dog. ",
    "naïve café, 你好，世界 🙂 and a family 👩‍👩‍👧 at the table. ",
    "def f(x):\n    return x  # a comment\n",
    "日本語のテキストと한국어 그리고 العربية. ",
    "don't, can't, won't: 1234567890 ! ? ; ",
]


def trained(pre_tokenizer, decoder) -> Tokenizer:
    """A small tokenizer made here, so that the test needs no model files."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer, tokenizer.decoder = pre_tokenizer, decoder
    trainer = trainers.BpeTrainer(
        vocab_size=420, special_tokens=[PAD], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tokenizer.train_from_iterator(CORPUS * 4, trainer)
    return tokenizer


@pytest.fixture(scope="module")
def bytewise() -> Tokenizer:
    """Splits a character of several bytes over several tokens."""
    return trained(pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel())


@pytest.fixture(scope="module")
def spaced() -> Tokenizer:
    """Drops the space before the first token of a text."""
    return trained(pre_tokenizers.Metaspace(), decoders.Metaspace())


def served(tokenizer: Tokenizer, prompt, output, skip: bool = True) -> str:
    """The text vLLM's detokenizer returns for output after prompt."""
    request = SimpleNamespace(
        request_id="request", prompt_token_ids=prompt, sampling_params=SamplingParams(skip_special_tokens=skip)
    )
    stream = FastIncrementalDetokenizer(SimpleNamespace(_tokenizer=tokenizer), request)
    stream.update(list(output), stop_terminated=False)
    return stream.output_text


def whole(tokenizer: Tokenizer, prompt, output, skip: bool = True) -> str:
    """The text of output from a decode stream primed with all of prompt."""
    stream = tokenizers.decoders.DecodeStream(ids=list(prompt), skip_special_tokens=skip)
    return "".join(stream.step(tokenizer, token) or "" for token in output)


@pytest.fixture
def primed(monkeypatch) -> list:
    """What each decode stream made during the test was primed with."""
    seen = []
    make = tokenizers.decoders.DecodeStream

    def recording(ids=None, skip_special_tokens=True):
        seen.append(ids)
        return make(ids=ids, skip_special_tokens=skip_special_tokens)

    monkeypatch.setattr(tokenizers.decoders, "DecodeStream", recording)
    return seen


def test_a_long_prompt_primes_the_stream_with_its_end(bytewise, primed):
    prompt = bytewise.encode(CORPUS[0] * 400).ids
    output = bytewise.encode(CORPUS[1]).ids
    assert len(prompt) > 100 * PRIMED
    assert served(bytewise, prompt, output) == whole(bytewise, prompt, output) == CORPUS[1]
    assert primed[0] == prompt[-PRIMED:]


@pytest.mark.parametrize("skip", [True, False])
def test_the_text_is_what_the_whole_prompt_gives(bytewise, spaced, skip):
    chosen = random.Random(7)
    for tokenizer in (bytewise, spaced):
        size = tokenizer.get_vocab_size()
        for case in range(300):
            text = "".join(chosen.choice(CORPUS) for _ in range(chosen.randint(8, 16)))
            prompt = tokenizer.encode(text).ids
            assert len(prompt) > PRIMED
            # Some prompts end anywhere, also inside a character.
            if case % 3 == 0:
                prompt = prompt[: chosen.randint(PRIMED + 1, len(prompt))]
            if case % 2:
                output = tokenizer.encode(chosen.choice(CORPUS)).ids[: chosen.randint(1, 30)]
            else:
                output = [chosen.randrange(size) for _ in range(chosen.randint(1, 12))]
            assert served(tokenizer, prompt, output, skip) == whole(tokenizer, prompt, output, skip), (prompt, output)


def test_a_prompt_that_ends_inside_a_character_is_primed_with_more(bytewise, primed):
    # A character the tokenizer has not seen takes one token for each byte.
    prompt = bytewise.encode(CORPUS[0] * 20 + UNSEEN_CHARACTER).ids
    cut = prompt[:-1]
    assert bytewise.decode(cut).endswith(detokenizer.INCOMPLETE_CHARACTER)
    output = [prompt[-1], *bytewise.encode(" done").ids]
    # The stream returns such a prompt's text with the output.
    assert served(bytewise, cut, output) == whole(bytewise, cut, output)
    assert CORPUS[0] in served(bytewise, cut, output)
    assert primed[0] == cut


def test_a_prompt_that_ends_in_skipped_tokens_is_primed_with_more(spaced, primed):
    padding = [spaced.token_to_id(PAD)] * (PRIMED + 8)
    prompt = spaced.encode(CORPUS[0] * 10).ids + padding
    output = spaced.encode("The fox").ids
    # Primed with skipped tokens only, the stream drops the space before the output.
    assert whole(spaced, prompt, output) == " The fox"
    assert whole(spaced, prompt[-PRIMED:], output) == "The fox"
    assert served(spaced, prompt, output) == " The fox"
    assert len(primed[-1]) > len(padding)
    # With special tokens kept, the end of the prompt has text of its own.
    assert served(spaced, prompt, output, skip=False) == whole(spaced, prompt, output, skip=False)


@pytest.mark.parametrize("prompt", [None, [], "short"])
def test_a_short_or_absent_prompt_is_passed_as_it_is(bytewise, primed, prompt):
    if prompt == "short":
        prompt = bytewise.encode(CORPUS[0]).ids[:PRIMED]
    output = bytewise.encode(CORPUS[2]).ids
    served(bytewise, prompt, output)
    assert primed[0] is prompt
