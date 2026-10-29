#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REQUIRED_VARS=(PYTHON_BIN INSTANCES GENERATED SOURCE_ROOT SDK_ROOT JAVA_HOME PARSER_JAR
               AST_CACHE_DIR OUTPUT_DIR MODEL BASE_URL)
for name in "${REQUIRED_VARS[@]}"; do
    if [[ -z ${!name:-} ]]; then
        echo "Required environment variable is not set: $name" >&2
        exit 2
    fi
done
ARGS=(--instances "$INSTANCES" --generated "$GENERATED" --source-root "$SOURCE_ROOT"
      --sdk-root "$SDK_ROOT" --java-home "$JAVA_HOME" --parser-jar "$PARSER_JAR"
      --ast-cache-dir "$AST_CACHE_DIR" --build-profiles "${BUILD_PROFILES:-$SCRIPT_DIR/build_profiles.json}"
      --skip-instances "${SKIP_INSTANCES:-$SCRIPT_DIR/skipped_instances.json}"
      --output-dir "$OUTPUT_DIR" --model "$MODEL" --base-url "$BASE_URL"
      --workers "${WORKERS:-4}" --max-rounds "${MAX_ROUNDS:-3}")
if [[ ${ONLINE:-0} == 1 ]]; then ARGS+=(--online); fi
if [[ ${RESUME:-0} == 1 || " $* " == *" --resume "* ]]; then ARGS+=(--resume)
elif [[ ${OVERWRITE:-0} == 1 ]]; then ARGS+=(--overwrite); fi
if [[ " $* " == *" --preflight "* || " $* " == *" --help "* ]]; then
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/run_compile_feedback.py" "${ARGS[@]}" "$@"
fi
mkdir -p "$OUTPUT_DIR"
"$PYTHON_BIN" -u "$SCRIPT_DIR/run_compile_feedback.py" "${ARGS[@]}" "$@" 2>&1 | tee -a "$OUTPUT_DIR/run_transcript.log"
