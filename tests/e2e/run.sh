#!/bin/sh
# Run the end-to-end tests against the image `docker buildx bake e2e` built.
#
#   run.sh <directory for the test models> [scenario...]
#
# Scenarios: vision, speech, audio, realtime and text run by default; processor only when named.
# ENGINE=stand-in runs stand_in_engine.py where the engine would run.
set -eu

IMAGE="${IMAGE:-inference-e2e:local}"
# One name per run, so that a run only ever removes its own container.
CONTAINER="inference-e2e-$$"
MODELS="$(mkdir -p "$1" && cd "$1" && pwd)"
shift
HERE="$(cd "$(dirname "$0")" && pwd)"
SERVED_NAME=lab
PORT=8000
ENGINE_PORT=18001
ENGINE="${ENGINE:-real}"
ENGINE_PROGRAM=/opt/tinfoil/single_use/engine.py
USER_ID=65534
USER_HOME=/home/model
# A home directory the download can write to as any user.
FETCH_HOME=/tmp
# More than Docker's default /dev/shm, which the CPU engine's buffer does not fit.
SHARED_MEMORY=1g
# How long the log may take to report a request that ends its worker.
REPORT_SECONDS=10
# What stand_in_engine.py logs before the identifier of a media item it took.
MEDIA_LINE="stand-in engine took a media item named "
VISION_MODEL=HuggingFaceTB/SmolVLM-256M-Instruct@d039ab0d4b9311b617e8ffec1d06c8464364aeb3
TEXT_MODEL=HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366fa6b3b4b768ec3050bf629380bac
# Their repositories also hold the weights in a format vLLM does not load.
UNUSED_WEIGHTS="onnx/*"
SPEECH_MODEL=openai/whisper-tiny@169d4a4341b33bc18d8881c4b69c2e104e1cc0af
# The repository also holds the weights in formats vLLM does not load.
SPEECH_FILES="config.json generation_config.json preprocessor_config.json model.safetensors tokenizer.json \
tokenizer_config.json vocab.json merges.txt normalizer.json added_tokens.json special_tokens_map.json"
AUDIO_MODEL=mistralai/Voxtral-Small-24B-2507@da5b42409f279fdd92febee0511a6c32828569c1
REALTIME_MODEL=mistralai/Voxtral-Mini-4B-Realtime-2602@2769294da9567371363522aac9bbcfdd19447add
# What vLLM's request handling loads of these models: their settings and their tokenizer.
MISTRAL_FILES="params.json tekken.json"
MISTRAL_FLAGS="--tokenizer-mode mistral --config-format mistral --load-format mistral"
PROCESSOR_MODEL=google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475
PROCESSOR_FILES="config.json generation_config.json processor_config.json tokenizer.json tokenizer_config.json \
chat_template.jinja"
PROCESSOR_ARGUMENTS="max_soft_tokens=70,140,280,560,1120"
# The routes a container's request policy admits; vLLM's chat routes when empty.
ROUTES=
# The processor arguments a chat request may set; none when empty.
ARGUMENTS=
# The media a chat request may carry; images when empty.
MEDIA=
VISION_ARGUMENTS="max_soft_tokens=70,140,280,560,1120,resample=0,2"
# The longest request a model is served with; the speech model's is the most its decoder takes.
SPEECH_MODEL_LENGTH=448
MODEL_LENGTH=4096

directory() { basename "${1%@*}"; }

# fetch <repository>@<revision> [argument...]: download the revision once, as the calling user.
fetch() {
    repository="$1"
    shift
    target="$MODELS/$(directory "$repository")"
    marker="$target/.fetched-${repository#*@}"
    [ -f "$marker" ] && return
    docker run --rm --user "$(id -u):$(id -g)" --env HOME="$FETCH_HOME" \
        --volume "$MODELS:/models" --entrypoint hf "$IMAGE" \
        download "${repository%@*}" "$@" --revision "${repository#*@}" --local-dir "/models/$(directory "$repository")"
    touch "$marker"
}

# refused_each: the gate's log has every reason the changed requests are refused for.
refused_each() {
    refusals="$(docker logs "$CONTAINER" 2>&1 | grep --fixed-strings "hand-off refused: ")"
    reasons="$(docker exec "$CONTAINER" env --unset=LD_PRELOAD python3 -I /opt/tests/e2e/hostile_worker.py --reasons)"
    if [ -z "$reasons" ]; then
        echo "the taken-over worker lists no reason for its cases" >&2
        exit 1
    fi
    printf '%s\n' "$reasons" | while IFS= read -r reason; do
        if ! printf '%s\n' "$refusals" | grep --quiet --fixed-strings -- "$reason"; then
            echo "the gate refused nothing with: $reason" >&2
            exit 1
        fi
    done
}

# start <model> <request policy> [vllm serve arguments...]
start() {
    model="/tinfoil/models/$(directory "$1")"
    policy="$2"
    shift 2
    set -- "$IMAGE" "$model" --served-model-name "$SERVED_NAME" --max-model-len "$MODEL_LENGTH" --port "$PORT" "$@"
    if [ "$ENGINE" = stand-in ]; then
        set -- --volume "$HERE/stand_in_engine.py:$ENGINE_PROGRAM:ro" "$@"
    fi
    docker run --detach --name "$CONTAINER" --network host \
        --user "$USER_ID:$USER_ID" --read-only --cap-drop ALL --security-opt no-new-privileges \
        --tmpfs /tmp:exec,mode=1777 --tmpfs "$USER_HOME:exec,mode=0700,uid=$USER_ID,gid=$USER_ID" \
        --shm-size "$SHARED_MEMORY" \
        --env HOME="$USER_HOME" --env SIDECAR_REQUEST_POLICY="$policy" --env SIDECAR_REQUEST_ROUTES="$ROUTES" \
        --env SIDECAR_PROCESSOR_ARGUMENTS="$ARGUMENTS" --env SIDECAR_REQUEST_MEDIA="$MEDIA" \
        --env VLLM_CPU_KVCACHE_SPACE=2 --env HF_HUB_OFFLINE=1 \
        --volume "$MODELS:/tinfoil/models:ro" "$@" > /dev/null
}

checks() {
    reference="http://127.0.0.1:$ENGINE_PORT"
    if [ "$ENGINE" = stand-in ]; then
        reference=-
    fi
    python3 "$HERE/checks.py" "http://127.0.0.1:$PORT" "$reference" "$SERVED_NAME" "$1"
}

# media_names: the names of the media items the stand-in engine logged, in order.
media_names() {
    docker logs "$CONTAINER" 2>&1 | sed --quiet "s/^.*$MEDIA_LINE//p"
}

# salted_media: a picture has one name under one cache salt and another name under another salt.
salted_media() {
    before="$(media_names | wc -l)"
    checks salted
    # shellcheck disable=SC2046 # a list of names
    set -- $(media_names | tail -n +"$((before + 1))")
    if [ "$#" -ne 3 ] || [ "$1" != "$2" ] || [ "$1" = "$3" ]; then
        echo "a picture under one cache salt twice and under another once was named: $*" >&2
        exit 1
    fi
}

# listed_arguments: a picture's name at the engine follows the processor argument a request sets.
listed_arguments() {
    before="$(media_names | wc -l)"
    checks arguments
    # shellcheck disable=SC2046 # a list of names
    set -- $(media_names | tail -n +"$((before + 1))")
    if [ "$#" -ne 3 ] || [ "$1" = "$2" ] || [ "$2" != "$3" ]; then
        echo "a picture processed one way once and another way twice was named: $*" >&2
        exit 1
    fi
}

stop() {
    status=$?
    if [ "$status" -ne 0 ]; then
        docker logs --tail 300 "$CONTAINER" 2>&1 || true
    fi
    docker rm --force "$CONTAINER" > /dev/null 2>&1 || true
}
trap stop EXIT

vision() {
    fetch "$VISION_MODEL" --exclude "$UNUSED_WEIGHTS"
    echo "== vision model, strict request policy"
    ARGUMENTS="$VISION_ARGUMENTS"
    set -- --enable-auto-tool-choice --tool-call-parser hermes --scheduling-policy priority --trust-request-mm-kwargs
    start "$VISION_MODEL" strict "$@"
    checks ready
    # A confined process in this container can do what a worker needs and no more.
    docker exec "$CONTAINER" env --unset=LD_PRELOAD PYTHONPATH=/opt/tinfoil \
        python3 /opt/tests/e2e/confinement_probe.py
    # The gate refuses each changed engine request for its own reason.
    docker exec "$CONTAINER" env --unset=LD_PRELOAD python3 -I /opt/tests/e2e/hostile_worker.py -- \
        "/tinfoil/models/$(directory "$VISION_MODEL")" --served-model-name "$SERVED_NAME" --max-model-len "$MODEL_LENGTH" "$@"
    refused_each
    checks served
    if [ "$ENGINE" = stand-in ]; then
        salted_media
        listed_arguments
    fi
    docker rm --force "$CONTAINER" > /dev/null
}

# refused_nothing: the gate took everything the workers handed over.
refused_nothing() {
    if docker logs "$CONTAINER" 2>&1 | grep --fixed-strings "hand-off refused: " >&2; then
        echo "the gate refused what a worker made of an honest request" >&2
        exit 1
    fi
}

speech() {
    # shellcheck disable=SC2086 # a list of file names
    fetch "$SPEECH_MODEL" $SPEECH_FILES
    echo "== speech model, strict request policy"
    ROUTES=transcription
    MODEL_LENGTH="$SPEECH_MODEL_LENGTH"
    start "$SPEECH_MODEL" strict
    checks speech
    refused_nothing
    docker rm --force "$CONTAINER" > /dev/null
}

audio() {
    # shellcheck disable=SC2086
    fetch "$AUDIO_MODEL" $MISTRAL_FILES
    echo "== audio chat model in front of a stand-in engine, strict request policy"
    ENGINE=stand-in
    MEDIA=audio
    # shellcheck disable=SC2086 # a list of flags
    start "$AUDIO_MODEL" strict $MISTRAL_FLAGS
    checks audio
    refused_nothing
    docker rm --force "$CONTAINER" > /dev/null
}

realtime() {
    # shellcheck disable=SC2086
    fetch "$REALTIME_MODEL" $MISTRAL_FILES
    echo "== realtime model in front of a stand-in engine, strict request policy"
    ENGINE=stand-in
    ROUTES=transcription,realtime
    # shellcheck disable=SC2086 # a list of flags
    start "$REALTIME_MODEL" strict $MISTRAL_FLAGS
    checks speech
    docker exec "$CONTAINER" env --unset=LD_PRELOAD python3 -I /opt/tests/e2e/realtime_session.py "$PORT" "$SERVED_NAME"
    refused_nothing
    docker rm --force "$CONTAINER" > /dev/null
}

processor() {
    # shellcheck disable=SC2086 # a list of file names
    fetch "$PROCESSOR_MODEL" $PROCESSOR_FILES
    echo "== gemma4's request handling in front of a stand-in engine, strict request policy"
    ENGINE=stand-in
    ARGUMENTS="$PROCESSOR_ARGUMENTS"
    start "$PROCESSOR_MODEL" strict --trust-request-mm-kwargs --limit-mm-per-prompt '{"video":0}'
    checks processor
    refused_nothing
    docker rm --force "$CONTAINER" > /dev/null
}

# The log says the request ended its worker or was refused at the gate, which can be after the checks return.
reported() {
    docker logs "$CONTAINER" 2>&1 | grep --quiet --extended-regexp "worker [0-9]* died on signal|hand-off refused"
}

text() {
    fetch "$TEXT_MODEL" --exclude "$UNUSED_WEIGHTS"
    echo "== text model, request policy off"
    start "$TEXT_MODEL" off
    checks survives
    waited=0
    until reported; do
        waited=$((waited + 1))
        [ "$waited" -lt "$REPORT_SECONDS" ] || exit 1
        sleep 1
    done
    docker rm --force "$CONTAINER" > /dev/null
}

[ "$#" -gt 0 ] || set -- vision speech audio realtime text
# Each scenario runs in a shell of its own, so that what it sets ends with it.
for scenario in "$@"; do
    case "$scenario" in
        vision | speech | audio | realtime | text | processor) ("$scenario") ;;
        *)
            echo "unknown scenario: $scenario" >&2
            exit 2
            ;;
    esac
done
