"""Start the stock vLLM server and let the gate reach its engine."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from single_use.relay import Relay  # noqa: E402


def install() -> None:
    import vllm.entrypoints.launchers.api_server.entry as entry

    init_app_state = entry.init_app_state

    async def init_app_state_and_relay(engine_client, state, args, supported_tasks=None):
        await init_app_state(engine_client, state, args, supported_tasks)
        state.single_use_relay = Relay(engine_client, supported_tasks or ())
        await state.single_use_relay.start()

    entry.init_app_state = init_app_state_and_relay


def main() -> None:
    from vllm.entrypoints.cli.main import main as vllm_main

    install()
    sys.argv = ["vllm", "serve", *sys.argv[1:]]
    vllm_main()


if __name__ == "__main__":
    main()
