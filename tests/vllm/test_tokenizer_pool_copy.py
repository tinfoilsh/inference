"""Check that a deep copy of the renderer's tokenizer pool is the pool, and that pickling still rebuilds it."""

import copy
import pickle

from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from vllm.tokenizers.hf import ThreadSafeHFTokenizerMixin, maybe_make_thread_pool

TEXT = "a small corpus of words"


def pooled():
    """A pool over a small tokenizer made here, so that the test needs no model files."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator([TEXT] * 4, trainers.BpeTrainer(vocab_size=60))
    pool = maybe_make_thread_pool(PreTrainedTokenizerFast(tokenizer_object=tokenizer), 2)
    assert isinstance(pool, ThreadSafeHFTokenizerMixin)
    return pool


def test_a_deep_copy_of_arguments_that_hold_the_pool_holds_the_pool():
    pool = pooled()
    assert copy.deepcopy({"tokenizer": pool})["tokenizer"] is pool


def test_pickling_still_builds_a_pool_of_its_own():
    pool = pooled()
    rebuilt = pickle.loads(pickle.dumps(pool))
    assert rebuilt is not pool
    assert isinstance(rebuilt, ThreadSafeHFTokenizerMixin)
    assert rebuilt.encode(TEXT) == pool.encode(TEXT)
