#!/bin/zsh
# Reproduction runs (exp/repro-local-2025 only, see repro/repro-local-2025.md): the generation
# settings of the old PC's uncommitted code, run on main's pipeline (Ollama, parsing,
# retries, evaluation).
#
# Usage:
#   scripts/run_repro_local.sh <model> <seed> <results_dir> <dataset[:sample[:sample_seed]]>...
#   scripts/run_repro_local.sh gpt-oss:20b 42 results/repro miracl-ja-dev
#
# Settings (env vars; defaults = the old PC's local diff):
#   PROMPTS  prompt names           (default: "simple_local cot_agr_local")
#   TEMP     temperature            (default: 0.3)
#   MAXTOK   max_new_tokens         (default: 16384)
#   EFFORT   reasoning effort       (default: low; "none" = do not send it)
#   RETRIES  max retries per query  (default: 3 = main. The local diff had 10)
#   K1 / B   BM25                   (default: main's 0.9 / 0.4. 2025 used 1.2 / 0.75)
# e.g. 11/29 conditions: PROMPTS="zs_1127 agr_1127" TEMP=1.0 MAXTOK=2048 EFFORT=none K1=1.2 B=0.75
#
# Rerunning the same command is safe: an evaluated run is skipped, a run with a ledger
# but no eval is resumed / replayed (--expansions-in).
set -u
if [[ -z "${CAFFEINATED:-}" ]]; then
  CAFFEINATED=1 exec caffeinate -dims "$0" "$@"
fi
if (( $# < 4 )); then
  sed -n '2,20p' "$0"; exit 2
fi
MODEL=$1; SEED=$2; OUT=$3; shift 3
PROMPTS=(${=PROMPTS:-simple_local cot_agr_local})
TEMP=${TEMP:-0.3}; MAXTOK=${MAXTOK:-16384}; EFFORT=${EFFORT:-low}
RETRIES=${RETRIES:-3}; K1=${K1:-0.9}; B=${B:-0.4}
MTAG=${MODEL//[:.\/]/-}
# The settings are part of the run name, so runs under other settings never share a ledger
CTAG="T${TEMP}_tok${MAXTOK}_eff${EFFORT}_r${RETRIES}_k${K1}b${B}"
cd "${0:A:h}/.."
mkdir -p "$OUT"
INFO="$OUT/run_info_${MTAG}_seed${SEED}.txt"
{
  echo "=== $(date '+%F %T') start: $MODEL seed $SEED: $* (prompts: $PROMPTS, $CTAG)"
  echo "git $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)$( [[ -n "$(git status --porcelain src)" ]] && echo ' (src has uncommitted changes)')"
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
    NAME="repro_${DTAG}_${MTAG}_${P}_${CTAG}_seed${SEED}"
    LEDGER="$OUT/expansions_${NAME}.jsonl"
    if [[ -e "$OUT/eval_${NAME}.json" ]]; then
      echo "--- $(date '+%F %T') skip $NAME (evaluated)" | tee -a "$INFO"; continue
    fi
    # No --json-schema: none of these prompts had one (array output)
    ARGS=(--dataset $DS $SARGS --prompt $P --backend ollama --model $MODEL --seed $SEED
          --temperature $TEMP --max-new-tokens $MAXTOK --max-retries $RETRIES
          --k1 $K1 --b $B --results-dir $OUT --run-name $NAME)
    [[ $EFFORT != none ]] && ARGS+=(--reasoning-effort $EFFORT)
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
