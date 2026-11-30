"""Check that the token selection the sparse indexer uploads for one step is its own memory."""

from types import SimpleNamespace

import numpy as np
import torch
from vllm.utils import torch_utils
from vllm.v1.attention.backends.mla.indexer import upload_shardq_indices
from vllm.v1.attention.ops import shardq
from vllm.v1.attention.ops.shardq import ShardQSplit

CPU = torch.device("cpu")
DECODES = 2


def split(local_token_ids) -> ShardQSplit:
    """A step whose first rank owns the given tokens after two decode tokens."""
    return ShardQSplit(
        num_decode_tokens=DECODES,
        token_ids=np.asarray(local_token_ids),
        num_tokens_per_rank=np.asarray([len(local_token_ids), 0]),
    )


def test_a_steps_indices_survive_the_next_step(monkeypatch):
    # The image is built without a GPU, where nothing can be pinned.
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    monkeypatch.setattr(shardq, "get_tp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=0))

    # Two decode requests of one token, then one of eight tokens of which this rank owns the first and last two.
    first_indices, first_starts = upload_shardq_indices(
        split([0, 1, 6, 7]), torch.tensor([0, 1, 2, 10], dtype=torch.int32), CPU
    )
    kept = first_indices.clone(), first_starts.clone()
    assert first_indices.tolist() == [0, 1, 2, 3, 8, 9]
    assert first_starts.tolist() == [0, 1, 2, 6]

    second_indices, second_starts = upload_shardq_indices(
        split([3, 4, 5]), torch.tensor([0, 1, 2, 8], dtype=torch.int32), CPU
    )
    assert second_indices.tolist() == [0, 1, 5, 6, 7]
    assert second_starts.tolist() == [0, 1, 2, 5]

    assert torch.equal(first_indices, kept[0]) and torch.equal(first_starts, kept[1])
    assert not np.shares_memory(first_indices.numpy(), second_indices.numpy())
    assert not np.shares_memory(first_starts.numpy(), second_starts.numpy())
