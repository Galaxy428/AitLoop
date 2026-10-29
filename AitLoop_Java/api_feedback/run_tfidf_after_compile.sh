#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REQUIRED_VARS=(PYTHON_BIN COMPILE_RUN_DIR INSTANCES FINAL_INSTANCES SOURCE_ROOT API_LIBRARY_DIR
               INTERNAL_USAGE_DIR JAVA_HOME PARSER_JAR AST_CACHE_DIR OUTPUT_DIR MODEL BASE_URL)
for name in "${REQUIRED_VARS[@]}"; do
    if [[ -z ${!name:-} ]]; then
        echo "Required environment variable is not set: $name" >&2
        exit 2
    fi
done
ARGS=(--compile-run-dir "$COMPILE_RUN_DIR" --instances "$INSTANCES"
      --final-instances "$FINAL_INSTANCES" --source-root "$SOURCE_ROOT"
      --api-library-dir "$API_LIBRARY_DIR" --internal-usage-dir "$INTERNAL_USAGE_DIR"
      --java-home "$JAVA_HOME" --parser-jar "$PARSER_JAR" --ast-cache-dir "$AST_CACHE_DIR"
      --skip-instances "${SKIP_INSTANCES:-$SCRIPT_DIR/skipped_instances.json}"
      --output-dir "$OUTPUT_DIR" --model "$MODEL" --base-url "$BASE_URL"
      --workers "${LLM_WORKERS:-4}" --h1-top-k "${H1_TOP_K:-20}"
      --h1-full-source-top-k "${H1_FULL_SOURCE_TOP_K:-5}"
      --timeout "${TIMEOUT:-180}" --retries "${RETRIES:-3}"
      --temperature "${TEMPERATURE:-0.1}" --max-tokens "${MAX_TOKENS:-64000}"
      --reasoning-effort "${REASONING_EFFORT:-low}")
if [[ ${DISABLE_THINKING:-0} == 1 ]]; then ARGS+=(--disable-thinking); fi
if [[ ${RESUME:-0} == 1 || " $* " == *" --resume "* ]]; then ARGS+=(--resume)
elif [[ ${OVERWRITE:-0} == 1 ]]; then ARGS+=(--overwrite); fi
if [[ " $* " == *" --preflight "* || " $* " == *" --help "* ]]; then
    exec "$PYTHON_BIN" -u "$SCRIPT_DIR/run_tfidf_after_compile.py" "${ARGS[@]}" "$@"
fi
mkdir -p "$OUTPUT_DIR"
"$PYTHON_BIN" -u "$SCRIPT_DIR/run_tfidf_after_compile.py" "${ARGS[@]}" "$@" 2>&1 | tee -a "$OUTPUT_DIR/run_transcript.log"
