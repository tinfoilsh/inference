"""Take the engine's place in the end-to-end tests and answer every request with one fixed sentence."""

import asyncio
import sys
from pathlib import Path
from unittest import mock

sys.path.append(str(Path(__file__).resolve().parent.parent))

from single_use import supervisor  # noqa: E402
from single_use.core_client import WorkerCoreClient  # noqa: E402
from single_use.relay import Relay  # noqa: E402

ANSWER = "The colors are red, green and blue."
# What the log says for every media item of a request, before the item's identifier.
MEDIA_LINE = "stand-in engine took a media item named "


def supported_tasks(model_config) -> tuple:
    """The tasks vLLM's engine reports for the model, read off the model's class."""
    from vllm.model_executor.model_loader import get_model_architecture
    from vllm.model_executor.models.interfaces import supports_realtime, supports_transcription
    from vllm.model_executor.models.interfaces_base import is_text_generation_model

    model, _ = get_model_architecture(model_config)
    tasks = ["generate"] if is_text_generation_model(model) else []
    if supports_transcription(model):
        if model.supports_transcription_only:
            return ("transcription",)
        tasks.append("transcription")
    if supports_realtime(model):
        tasks.append("realtime")
    return tuple(tasks)


def build_engine(serve_arguments):
    """vLLM's engine client as `vllm serve` builds it, with canned answers where the engine would be."""
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.common.cli_args import init_parser_plugin
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import EngineCoreClient

    class CannedCore(WorkerCoreClient):
        """A worker's engine client that also makes up the engine's outputs."""

        def __init__(self, tasks: tuple) -> None:
            super().__init__()
            self.supported_tasks = tasks
            self.outputs_queue: asyncio.Queue = asyncio.Queue()
            self.answer: list[int] = []

        async def get_output_async(self):
            return await self.outputs_queue.get()

        async def add_request_async(self, request) -> None:
            for item in request.mm_features or ():
                print(f"{MEDIA_LINE}{item.identifier}", file=sys.stderr, flush=True)
            tokens = self.answer[: request.sampling_params.max_tokens or len(self.answer)]
            ending = FinishReason.STOP if len(tokens) == len(self.answer) else FinishReason.LENGTH
            for position, token in enumerate(tokens):
                finished = ending if position == len(tokens) - 1 else None
                output = EngineCoreOutput(request_id=request.request_id, new_token_ids=[token], finish_reason=finished)
                # Looked up on each call: the relay wraps this method.
                self.outputs_queue.put_nowait(EngineCoreOutputs(outputs=[output]))

        async def abort_requests_async(self, request_ids: list[str]) -> None:
            pass

    init_parser_plugin(serve_arguments)
    engine_arguments = AsyncEngineArgs.from_cli_args(serve_arguments)
    vllm_config = engine_arguments.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
    core = CannedCore(supported_tasks(vllm_config.model_config))
    with mock.patch.object(EngineCoreClient, "make_async_mp_client", staticmethod(lambda *_, **__: core)):
        engine = AsyncLLM.from_vllm_config(
            vllm_config=vllm_config, usage_context=UsageContext.OPENAI_API_SERVER, disable_log_stats=True
        )
    core.answer = engine.renderer.tokenizer.encode(ANSWER, add_special_tokens=False)
    return engine


async def serve(serve_arguments, engine) -> None:
    import uvicorn
    from vllm.entrypoints.launchers.api_server.app_state import init_app_state
    from vllm.entrypoints.launchers.app import build_app

    tasks = engine.engine_core.supported_tasks
    application = build_app(serve_arguments, tasks, engine.model_config)
    await init_app_state(engine, application.state, serve_arguments, tasks)
    await Relay(engine, tasks).start()
    # Started now, so that the workers' outputs do not pile up before the server's first request.
    engine._run_output_handler()
    configuration = uvicorn.Config(
        application, host=serve_arguments.host, port=serve_arguments.port, log_level="warning", access_log=False
    )
    application.state.server = server = uvicorn.Server(configuration)
    print(f"stand-in engine answers every request with {ANSWER!r}", file=sys.stderr, flush=True)
    await server.serve()


def main() -> None:
    serve_arguments = supervisor.parse_serve_arguments(sys.argv[1:])
    asyncio.run(serve(serve_arguments, build_engine(serve_arguments)))


if __name__ == "__main__":
    main()
