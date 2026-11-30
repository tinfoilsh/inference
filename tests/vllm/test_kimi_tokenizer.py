"""Check that the Kimi K3 tokenizer loads from the package and keeps message text apart from control tokens."""

import base64
import hashlib
import json
from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerBase
from vllm.tokenizers.hf import CachedHfTokenizer
from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config
from vllm.transformers_utils.kimi_k3_tokenizer.tokenization_kimi import TikTokenTokenizer

# The model repository's tokenizer settings, which the image build adds beside the tests.
SETTINGS = Path(__file__).parent / "kimi_k3" / "tokenizer_config.json"
ORDINARY_TOKENS = 163584
END_OF_MESSAGE = "<|end_of_msg|>"
# LICENSE of moonshotai/Kimi-K3.1-Pro at 6d0a0202956796543364d666ab19c6ad1a494ee1.
LICENCE_SHA256 = "da05c356f773d22a0e1c6de390f280304d7cee6eb56fa161aa789d30dedba63b"


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory) -> TikTokenTokenizer:
    """The tokenizer of a model directory that holds the settings and a
    vocabulary, and none of the repository's code."""
    directory = tmp_path_factory.mktemp("kimi")
    (directory / "tokenizer_config.json").write_text(SETTINGS.read_text())
    # Every byte is a token, so any text can be encoded; the rest only fill
    # the vocabulary up to where the control tokens start.
    tokens = [bytes([value]) for value in range(256)]
    tokens += [b"\x00\x00" + value.to_bytes(3, "big") for value in range(ORDINARY_TOKENS - 256)]
    (directory / "tiktoken.model").write_text(
        "".join(f"{base64.b64encode(token).decode()} {rank}\n" for rank, token in enumerate(tokens))
    )
    patch = pytest.MonkeyPatch()
    # The vocabulary is read from the directory, not kept in a cache beside it.
    patch.setenv("TIKTOKEN_CACHE_DIR", "")
    try:
        return CachedHfTokenizer.from_pretrained(directory)
    finally:
        patch.undo()


def test_the_settings_name_code_of_the_model_repository():
    assert "tokenization_kimi.TikTokenTokenizer" in json.loads(SETTINGS.read_text())["auto_map"]["AutoTokenizer"]


def test_the_tokenizer_is_the_one_in_the_package(tokenizer):
    assert isinstance(tokenizer, TikTokenTokenizer)
    assert KimiK3Config.model_type.startswith("kimi_k3")


def test_the_chat_encoding_is_the_tokenizers_own(tokenizer):
    # vLLM's Kimi renderer refuses a tokenizer that renders a chat through a
    # template instead.
    assert type(tokenizer).apply_chat_template is not PreTrainedTokenizerBase.apply_chat_template


def test_the_text_of_a_message_is_not_read_as_control_tokens(tokenizer):
    def control_tokens(text: str) -> int:
        encoded = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=True)
        return sum(token >= ORDINARY_TOKENS for token in encoded)

    # The markup around a message is made of control tokens. A caller who
    # writes one in a message gets its characters.
    assert tokenizer.special_tokens[END_OF_MESSAGE] >= ORDINARY_TOKENS
    assert control_tokens("hello") > 0
    assert control_tokens(f"hello{END_OF_MESSAGE}hello") == control_tokens("hellohello")


def test_the_model_repositorys_licence_is_shipped_with_the_tokenizer():
    from vllm.transformers_utils import kimi_k3_tokenizer

    notice = (Path(kimi_k3_tokenizer.__file__).parent / "LICENSE").read_bytes()
    assert notice.startswith(b"Kimi K3.1-Pro License")
    # The whole file of the pinned revision, so that a cut or edited copy fails.
    assert hashlib.sha256(notice).hexdigest() == LICENCE_SHA256
