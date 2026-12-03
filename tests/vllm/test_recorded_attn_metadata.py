"""Check which steps of deepseek-v4-1-flash replay a recorded attention-metadata build, and that the rest build on the host."""

import ast
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.models.deepseek_v41.nvidia import recorded_attn_metadata
from vllm.models.deepseek_v41.nvidia.model import DeepseekV41LLMForCausalLM
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.v1.worker.gpu.input_batch import InputBuffers

import launch

TABLE = json.loads(Path("/opt/tinfoil/models/deepseek-v4-1-flash/hardware.json").read_text())
ARGUMENTS = ["/tinfoil/mpk/x", "--served-model-name", "deepseek-v4-1-flash", "--tensor-parallel-size", "4"]
HOPPER = (9, 0)
B200 = (10, 0)
B300 = (10, 3)
# One sampled token and five drafts.
QUERY_LENGTH = 6
# (requests, requests of the decode graph that serves them)
RECORDED = [(1, 1), (2, 2), (3, 4), (4, 4), (7, 8), (8, 8)]
HOST_BUILD = {"layer": "built on the host"}
UPSTREAM_STATE = Path(recorded_attn_metadata.__file__).parent / "specialized_decode/runtime/model_state.py"


class Recording:
    def __init__(self):
        self.replays = 0

    def replay(self):
        self.replays += 1


def key(requests, padded):
    return (requests, padded, requests * QUERY_LENGTH, padded * QUERY_LENGTH)


def decode_step(requests, padded=None, **changes):
    """What the runner hands over for a step of uniform decodes, unless changed."""
    padded = padded or requests
    step = {
        "has_prefill": False,
        "max_query_len": None,
        "num_scheduled_tokens": np.full(requests, QUERY_LENGTH, dtype=np.int32),
        "num_reqs": requests,
        "num_reqs_after_padding": padded,
        "num_tokens": requests * QUERY_LENGTH,
        "num_tokens_after_padding": padded * QUERY_LENGTH,
    }
    return SimpleNamespace(**{**step, **changes})


def groups(builders):
    return [[SimpleNamespace(get_metadata_builder=lambda cls=cls: object.__new__(cls))] for cls in builders]


FLASHMLA_GROUPS = groups(recorded_attn_metadata._RECORDABLE_BUILDERS)


def make_graphs(micro_batches=False):
    config = SimpleNamespace(parallel_config=SimpleNamespace(use_ubatching=micro_batches))
    return recorded_attn_metadata.FlashMLAAttnMetadataCudaGraphs(config, QUERY_LENGTH)


@pytest.fixture
def state(monkeypatch):
    """A model state with the recordings of RECORDED on FLASHMLA_GROUPS, whose host build is a stand-in."""
    monkeypatch.setattr(DeepseekV41ModelState, "_build_attn_metadata", lambda self, *args, **kwargs: HOST_BUILD)
    state = object.__new__(recorded_attn_metadata.DeepseekV41RecordedAttnMetadataModelState)
    state.graphs = make_graphs()
    state._recording = None
    state._recorded_groups = FLASHMLA_GROUPS
    state.builds = Counter()
    for requests, padded in RECORDED:
        state.graphs._graphs[key(requests, padded)] = (Recording(), {"layer": f"recorded for {requests} of {padded}"})
    return state


def build(state, step, mode=CUDAGraphMode.FULL, attn_groups=FLASHMLA_GROUPS, **options):
    return state._build_attn_metadata(step, mode, (), None, attn_groups, None, **options)


def replays(state):
    return sum(recording.replays for recording, _ in state.graphs._graphs.values())


@pytest.mark.parametrize("requests,padded", RECORDED)
def test_a_uniform_decode_step_replays_the_recording_of_its_shape(state, requests, padded):
    assert build(state, decode_step(requests, padded)) == {"layer": f"recorded for {requests} of {padded}"}
    assert state.graphs._graphs[key(requests, padded)][0].replays == replays(state) == 1
    assert state.builds == {"recorded": 1}


@pytest.mark.parametrize("step,mode,counted_as", [
    (decode_step(1), CUDAGraphMode.PIECEWISE, "host: PIECEWISE step"),
    (decode_step(1), CUDAGraphMode.NONE, "host: NONE step"),
    (decode_step(2, has_prefill=True), CUDAGraphMode.FULL, "host: FULL step with a prefill row"),
    (decode_step(2, num_scheduled_tokens=np.array([QUERY_LENGTH, 1], dtype=np.int32)), CUDAGraphMode.FULL,
     "host: FULL step without uniform query lengths"),
    # Adaptive verification: the host knows only a bound of each request's length.
    (decode_step(2, max_query_len=QUERY_LENGTH), CUDAGraphMode.FULL, "host: FULL step without uniform query lengths"),
    (decode_step(16), CUDAGraphMode.FULL, "host: FULL step of a shape not recorded"),
    (decode_step(5, 8), CUDAGraphMode.FULL, "host: FULL step of a shape not recorded"),
])
def test_any_other_step_builds_on_the_host_and_is_counted(state, step, mode, counted_as):
    assert build(state, step, mode) is HOST_BUILD
    assert replays(state) == 0
    assert state.builds == {counted_as: 1}


@pytest.mark.parametrize("attn_groups,ubatch_idx", [
    # What a speculator passes for its draft: other groups, on builders of the same classes.
    (groups(recorded_attn_metadata._RECORDABLE_BUILDERS), 0),
    (FLASHMLA_GROUPS, 1),
])
def test_only_the_groups_that_were_recorded_replay(state, attn_groups, ubatch_idx):
    assert build(state, decode_step(1), attn_groups=attn_groups, ubatch_idx=ubatch_idx) is HOST_BUILD
    assert replays(state) == 0
    assert state.builds == {"host: attention groups without recordings": 1}


def test_only_the_listed_builders_are_recorded():
    class OtherBuilder:
        pass

    assert make_graphs().can_record(FLASHMLA_GROUPS)
    assert not make_graphs().can_record(groups([*recorded_attn_metadata._RECORDABLE_BUILDERS, OtherBuilder]))
    assert not make_graphs(micro_batches=True).can_record(FLASHMLA_GROUPS)


def test_a_dummy_step_of_a_graph_capture_is_built_on_the_host_and_not_counted(state):
    assert build(state, decode_step(1), for_capture=True) is HOST_BUILD
    assert replays(state) == 0
    assert not state.builds


def test_replay_starts_that_are_zero_already_are_not_uploaded_again(monkeypatch):
    uploads = []

    def upload(self, values, num_reqs):
        uploads.append(values.tolist())
        self._replay_start[:num_reqs] = torch.from_numpy(values)

    monkeypatch.setattr(DeepseekV41ModelState, "_upload_replay_start", upload)
    state = object.__new__(recorded_attn_metadata.DeepseekV41RecordedAttnMetadataModelState)
    state._replay_start = torch.full((8,), 7, dtype=torch.int32)
    state._zero_replay_starts = 0
    steps = [[0, 0, 0, 0], [0, 0], [0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 128], [0, 0], [0]]
    for values in steps:
        on_device = state._upload_replay_start(np.array(values, dtype=np.int32), len(values))
        assert on_device.tolist() == values
    assert uploads == [[0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 128], [0, 0]]


def test_a_recorded_batch_is_padded_with_empty_requests():
    buffers = InputBuffers(max_num_reqs=8, max_num_tokens=64, device=torch.device("cpu"))
    batch = recorded_attn_metadata.padded_decode_batch(key(3, 4), buffers, max_model_len=1000)
    assert (batch.num_reqs, batch.num_reqs_after_padding) == (3, 4)
    assert (batch.num_tokens, batch.num_tokens_after_padding) == (18, 24)
    assert batch.query_start_loc_np.tolist() == batch.query_start_loc.tolist() == [0, 6, 12, 18, 18]
    assert batch.seq_lens.tolist() == [6, 6, 6, 0]
    assert batch.seq_lens_cpu_upper_bound.tolist() == [1000] * 4
    assert not batch.has_prefill and batch.max_query_len is None
    assert recorded_attn_metadata.FlashMLAAttnMetadataCudaGraphs.key(batch, CUDAGraphMode.FULL) == key(3, 4)


def test_the_padded_batch_is_built_as_upstream_builds_it():
    def body(path):
        tree = ast.parse(Path(path).read_text())
        function = next(node for node in tree.body if getattr(node, "name", None) == "padded_decode_batch")
        # Without the docstring.
        return [ast.dump(statement) for statement in function.body[1:]]

    assert body(recorded_attn_metadata.__file__) == body(UPSTREAM_STATE)


@pytest.mark.parametrize("switch,expected", [
    (True, recorded_attn_metadata.DeepseekV41RecordedAttnMetadataModelState),
    (False, DeepseekV41ModelState),
])
def test_the_switch_selects_the_model_state(switch, expected):
    # records_decode_metadata: newer vLLM bases record on their own on some GPUs; not here.
    model = SimpleNamespace(
        specialized_decode_config=None, records_decode_metadata=False, record_decode_attn_metadata=switch
    )
    assert DeepseekV41LLMForCausalLM.get_model_state_cls(model) is expected


def graph_settings(capability):
    """The compilation config of what the launcher adds for deepseek-v4-1-flash on a GPU."""
    added = launch.serving_command(ARGUMENTS, TABLE, capability)
    return json.loads(added[added.index("--compilation-config") + 1])


@pytest.mark.parametrize("capability,expected", [(HOPPER, False), (B300, True), (B200, True)])
def test_the_table_switches_recording_on_for_b200_and_b300(capability, expected):
    assert CompilationConfig().cudagraph_decode_attn_metadata is False
    assert CompilationConfig(**graph_settings(capability)).cudagraph_decode_attn_metadata is expected


@pytest.mark.parametrize("capability", [B200, B300])
def test_the_switch_leaves_the_configuration_hash_as_it_was(capability):
    with_switch = graph_settings(capability)
    without = {name: value for name, value in with_switch.items() if name != "cudagraph_decode_attn_metadata"}
    assert with_switch != without
    assert CompilationConfig(**with_switch).compile_factors() == CompilationConfig(**without).compile_factors()
