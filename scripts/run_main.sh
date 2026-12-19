#!/bin/zsh
# Production generation (docs/2026-12-19-experiment-design.md §4.4, stages 2 and 5):
# one model × one seed × the given datasets × prompts A・B・C, each generated, searched
# and evaluated by src/03_gpt_expand.py with the settings fixed for every prompt.
#
# Usage:
#   scripts/run_main.sh <model> <seed> <results_dir> <dataset[:sample[:sample_seed]]>...
#   scripts/run_main.sh gpt-oss:20b 42 results/main miracl-ja-dev jagovfaqs-test:500:0 miracl-ja-train:500:0
#
# Rerunning the same command is safe: a run with an eval_*.json is skipped, and a run
# whose ledger exists without one is resumed or replayed (--expansions-in). After a stop
# because Ollama went down, fix the server and rerun the command.
# PROMPTS="a_direct" limits the prompts (default: all three).
# The Mac is kept awake (caffeinate). Do not use the same Ollama for anything else meanwhile.
set -u
if [[ -z "${CAFFEINATED:-}" ]]; then
  CAFFEINATED=1 exec caffeinate -dims "$0" "$@"
fi
if (( $# < 4 )); then
  sed -n '2,15p' "$0"; exit 2
fi
MODEL=$1; SEED=$2; OUT=$3; shift 3
PROMPTS=(${=PROMPTS:-a_direct b_steps c_answer})
MTAG=${MODEL//[:.\/]/-}
cd "${0:A:h}/.."
mkdir -p "$OUT"
INFO="$OUT/run_info_${MTAG}_seed${SEED}.txt"
{
  echo "=== $(date '+%F %T') start: $MODEL seed $SEED: $* (prompts: $PROMPTS)"
  echo "git $(git rev-parse --short HEAD)$( [[ -n "$(git status --porcelain src)" ]] && echo ' (src has uncommitted changes)')"
  echo "ollama $(ollama -v 2>&1 | tail -1)"
} | tee -a "$INFO"

for SPEC in "$@"; do
  DS=${SPEC%%:*}; REST=${SPEC#$DS}; SAMPLE=""; SSEED=""
  [[ -n $REST ]] && { REST=${REST#:}; SAMPLE=${REST%%:*}; [[ $REST == *:* ]] && SSEED=${REST#*:}; }
  SARGS=(); DTAG=$DS
  if [[ -n $SAMPLE ]]; then
    SARGS=(--sample $SAMPLE --sample-seed ${SSEED:-0}); DTAG="${DS}-s${SAMPLE}-ss${SSEED:-0}"
  fi
  for P in $PROMPTS; do
    NAME="main_${DTAG}_${MTAG}_${P}_seed${SEED}"
    LEDGER="$OUT/expansions_${NAME}.jsonl"
    if [[ -e "$OUT/eval_${NAME}.json" ]]; then
      echo "--- $(date '+%F %T') skip $NAME (evaluated)" | tee -a "$INFO"; continue
    fi
    ARGS=(--dataset $DS $SARGS --prompt $P --backend ollama --model $MODEL --seed $SEED
          --reasoning-effort medium --max-new-tokens 4096 --json-schema
          --results-dir $OUT --run-name $NAME)
    [[ -e $LEDGER ]] && ARGS+=(--expansions-in $LEDGER)
    echo "--- $(date '+%F %T') start $NAME" | tee -a "$INFO"
    PYTHONUNBUFFERED=1 uv run python src/03_gpt_expand.py $ARGS >> "$OUT/log_${NAME}.txt" 2>&1
    RC=$?
    echo "--- $(date '+%F %T') exit $RC $NAME" | tee -a "$INFO"
    if (( RC != 0 )); then
      echo "✗ stopped at $NAME (see $OUT/log_${NAME}.txt). Rerun the same command to resume" | tee -a "$INFO"
      exit $RC
    fi
  done
done
echo "=== $(date '+%F %T') all done" | tee -a "$INFO"
