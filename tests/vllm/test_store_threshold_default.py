"""Check that the environment sets the store threshold of the host cache tier where the extra config sets none."""

import pytest
from vllm.v1.kv_offload.base import ReqContext, StoreTrigger, make_offload_key
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

VARIABLE = "VLLM_KV_OFFLOAD_STORE_THRESHOLD"
SKIPPED = CPUOffloadingMetrics.STORES_SKIPPED
SECOND_OFFER = 2
BLOCK_TOKENS = 16
BLOCK_BYTES = 8
CONTEXT_TOKENS = 4096
HOST_BYTES = 1 << 16
HASH_BYTES = 8
PREFIX = [make_offload_key(bytes([chunk]) * HASH_BYTES, 0) for chunk in range(3)]


class Tier:
    """The two readers of the threshold: the manager, and the metric definitions that the API server asks for."""

    def __init__(self, **extra_config):
        extra_config["cpu_bytes_to_use"] = HOST_BYTES
        config = OffloadingConfig(
            groups=(OffloadingGroupConfig(BLOCK_TOKENS, ("layer",), 0),),
            worker_kv_bytes_per_block=BLOCK_BYTES,
            enable_kv_cache_events=False,
            extra_config=extra_config,
            engine_id="engine",
            model=OffloadingModelConfig(name="model", dtype="float16", max_model_len=CONTEXT_TOKENS),
            cache=OffloadingCacheConfig(tokens_per_hash=BLOCK_TOKENS, blocks_per_chunk=1),
            parallel=OffloadingParallelConfig(
                rank=0,
                world_size=1,
                local_world_size=1,
                tp_size=1,
                pp_size=1,
                pcp_size=1,
                dcp_size=1,
                data_parallel_index=0,
                data_parallel_size=1,
                data_parallel_rank_local=None,
                is_parallelism_agnostic=False,
            ),
        )
        self.manager = CPUOffloadingSpec(config).get_manager()
        self.declared = set(CPUOffloadingSpec.build_metric_definitions(extra_config))

    def stored(self, request: str) -> list:
        """The chunks of the prefix that the manager takes when a request offers them."""
        return self.manager.prepare_store(
            PREFIX, ReqContext(req_id=request), trigger=StoreTrigger.ON_COMPUTE
        ).keys_to_store

    def reported(self) -> dict:
        """The counters and gauges the manager reports, each of which the API server must know."""
        types, values = self.manager.get_stats().metric_sections()
        assert set(types) <= self.declared
        return values


@pytest.fixture(autouse=True)
def no_variable(monkeypatch):
    monkeypatch.delenv(VARIABLE, raising=False)


def test_without_the_variable_a_prefix_is_stored_when_it_is_first_offered():
    tier = Tier()
    assert tier.stored("first") == PREFIX
    assert SKIPPED not in tier.declared and SKIPPED not in tier.reported()


def test_the_variable_keeps_a_prefix_out_until_another_request_offers_it(monkeypatch):
    monkeypatch.setenv(VARIABLE, str(SECOND_OFFER))
    tier = Tier()
    assert tier.stored("first") == []
    assert tier.reported()[SKIPPED] == {(): len(PREFIX)}
    assert tier.stored("second") == PREFIX
    assert tier.reported()[SKIPPED] == {(): 0}


def test_a_threshold_in_the_extra_config_comes_before_the_variable(monkeypatch):
    monkeypatch.setenv(VARIABLE, str(SECOND_OFFER))
    tier = Tier(store_threshold=0)
    assert tier.stored("first") == PREFIX
    assert SKIPPED not in tier.declared and SKIPPED not in tier.reported()
    monkeypatch.delenv(VARIABLE)
    tier = Tier(store_threshold=SECOND_OFFER)
    assert tier.stored("first") == [] and tier.stored("second") == PREFIX
    assert SKIPPED in tier.declared and SKIPPED in tier.reported()


def test_a_variable_that_is_no_number_matters_only_where_the_extra_config_sets_no_threshold(monkeypatch):
    monkeypatch.setenv(VARIABLE, "twice")
    tier = Tier(store_threshold=SECOND_OFFER)
    assert tier.stored("first") == [] and tier.stored("second") == PREFIX
    with pytest.raises(ValueError, match="twice"):
        Tier()
