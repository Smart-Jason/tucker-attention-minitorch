#!/usr/bin/env bash
# Run all the experiments (E0-E3 in docs/experiment_plan.md) for every attention
# variant in one go, on one machine, from one commit, so the numbers are comparable.
#
#   bash scripts/run_all_experiments.sh                     # everything (~9-10 h on the laptop)
#   STAGES="e0 e1 e2" bash scripts/run_all_experiments.sh   # only some stages
#   VARIANTS="mha tucker:ranks=8,32,32" bash scripts/run_all_experiments.sh
#   SMOKE=1 bash scripts/run_all_experiments.sh             # tiny version of everything (~10 min),
#                                                           # to check the pipeline before the real run
#
# Stages:
#   e0  tests (kv cache + every variant + tucker). Stops here if anything fails.
#   e1  decode speed / cache size, all variants interleaved, ROUNDS rounds   (~30 min)
#   e2  training step speed, all variants interleaved, ROUNDS rounds         (~20 min)
#   e3  IWSLT training + BLEU, one variant after another                     (~80 min each)
#   e3eval  bigger eval of finished e3 runs: full val set + BLEU on EVAL_N test
#           sentences with a bootstrap interval (project/eval_iwslt.py)      (~25 min each)
#
# Variants are "name" or "name:key=value" (several args: "name:a=1/b=2"); the
# args go to --attn-arg. Variants whose builder isn't in project/benchmark.py
# yet are skipped with a warning.
#
# Safe to rerun after a crash / reboot: e3 resumes from the last finished epoch
# and skips runs that already have a BLEU score. e1 / e2 just append more rows
# (the plots average over them), so rerun those only if they didn't finish.
#
# Laptop: plug in, turn off sleep, and start it inside tmux so closing the
# terminal doesn't kill it:  tmux new -s exp   (detach: ctrl-b d, back: tmux a -t exp)
set -uo pipefail
cd "$(dirname "$0")/.."

STAGES=${STAGES:-"e0 e1 e2 e3 e3eval"}
EVAL_N=${EVAL_N:-500}
ROUNDS=${ROUNDS:-2}
EPOCHS=${EPOCHS:-5}
# equal-cache pairs first, so if we run out of time the main comparison is done
VARIANTS=${VARIANTS:-"mha gqa:n_kv=2 tucker:ranks=8,64,64 mqa tucker:ranks=8,32,32 tucker:ranks=8,16,16 tucker:ranks=4,32,32"}
OUT=${OUT:-"results/final_$(hostname)"}
RUNS_DIR=runs
FIG_DIR=${FIG_DIR:-"figures/final_$(hostname)"}
E3_EXTRA=()
PLOT_EXTRA=()
if [ "${SMOKE:-0}" = 1 ]; then  # tiny sizes, separate output folders (all gitignored)
  ROUNDS=1; EPOCHS=1; OUT=results/smoke; RUNS_DIR=runs/smoke_all; FIG_DIR=figures/smoke
  E3_EXTRA=(--max-steps 3 --bleu-samples 3 --val-samples 64)
  EVAL_N=3
  PLOT_EXTRA=(--allow-short)
  rm -rf "$OUT" "$RUNS_DIR"; mkdir -p "$RUNS_DIR"
  [ -d runs/tokenizer_vocab10000 ] && cp -r runs/tokenizer_vocab10000 "$RUNS_DIR/"  # same tokenizer, no retraining
fi
LOG_DIR="logs_runs/all_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT" "$LOG_DIR"

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/progress.log"; }

# --- checks -----------------------------------------------------------------
if [ -n "$(git status --porcelain --untracked-files=no)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
  echo "uncommitted changes, so results would be marked +dirty. Commit first (or ALLOW_DIRTY=1)."
  git status --short --untracked-files=no
  exit 1
fi

registered=$(python -c "from project.benchmark import ATTENTION_BUILDERS as A; print(' '.join(A))") || exit 1
todo=()
for v in $VARIANTS; do
  if [[ " $registered " == *" ${v%%:*} "* ]]; then todo+=("$v"); else log "skip $v: '${v%%:*}' not registered in project/benchmark.py"; fi
done
log "commit $(git rev-parse --short HEAD), stages: $STAGES, variants: ${todo[*]}, results -> $OUT, logs -> $LOG_DIR"

# "tucker:ranks=8,32,32" -> --attn tucker --attn-arg ranks=8,32,32
attn_flags() {
  local v=$1 name=${1%%:*}
  flags=(--attn "$name")
  if [[ $v == *:* ]]; then
    IFS=/ read -ra kvs <<< "${v#*:}"
    for kv in "${kvs[@]}"; do flags+=(--attn-arg "$kv"); done
  fi
}

failed=()
run() {  # run <log name> <cmd...>: log output, keep going if it fails
  local name=$1; shift
  "$@" >> "$LOG_DIR/$name.log" 2>&1
  local code=$?
  if [ $code -ne 0 ]; then log "FAILED ($code): $* (see $LOG_DIR/$name.log)"; failed+=("$name"); fi
  return $code
}

# --- e0: tests ----------------------------------------------------------------
if [[ " $STAGES " == *" e0 "* ]]; then
  log "e0: tests"
  if ! run e0_tests python -m pytest -q tests/test_kv_cache.py tests/test_attention_variants.py \
      tests/test_tucker_reference.py tests/test_tucker_attention.py; then
    log "tests failed, stopping (fix them first; the log has the details)"
    exit 1
  fi
  tail -n 1 "$LOG_DIR/e0_tests.log" | tee -a "$LOG_DIR/progress.log"
fi

# --- e1: decode ------------------------------------------------------------------
# batch 1 and 8 also time the no-cache baseline (fig 3); 16 and 32 only the cache,
# where cache size starts to matter (see the early results in the experiment plan)
E1_SETTINGS=("1|64 256 1024 2048|" "8|64 256 1024 2048|"
             "16|64 256 1024|--skip-nocache" "32|64 256 1024|--skip-nocache")
E2_SEQS="40 128 256"
if [ "${SMOKE:-0}" = 1 ]; then E1_SETTINGS=("1|64|" "8|64|--skip-nocache"); E2_SEQS=40; fi
if [[ " $STAGES " == *" e1 "* ]]; then
  for round in $(seq "$ROUNDS"); do
    for s in "${E1_SETTINGS[@]}"; do
      IFS='|' read -r batch ctxs extra <<< "$s"
      for v in "${todo[@]}"; do
        attn_flags "$v"
        log "e1 round $round/$ROUNDS batch $batch $v"
        # shellcheck disable=SC2086
        run e1_decode python -u -m project.benchmark decode "${flags[@]}" --batch "$batch" --ctx $ctxs \
          --steps 12 $extra --out "$OUT/e1_decode.csv"
      done
    done
  done
fi

# --- e2: training step --------------------------------------------------------------
if [[ " $STAGES " == *" e2 "* ]]; then
  for round in $(seq "$ROUNDS"); do
    for fused in "" "--fused"; do
      for v in "${todo[@]}"; do
        attn_flags "$v"
        log "e2 round $round/$ROUNDS ${fused:-unfused} $v"
        # shellcheck disable=SC2086
        run e2_train python -u -m project.benchmark train "${flags[@]}" --seq $E2_SEQS --batch 32 \
          --reps 3 $fused --out "$OUT/e2_train.csv"
      done
    done
  done
fi

# --- e3: IWSLT --------------------------------------------------------------------------
# same name train_iwslt picks by default, e.g. tucker_ranks8-32-32_lr0.002_seed11111_fused
run_name_for() {
  attn_flags "$1"
  python -c "
import sys; sys.argv = ['x'] + sys.argv[1:] + ['--fused']
from project.train_iwslt import parse_args, default_run_name
print(default_run_name(parse_args()))" "${flags[@]}"
}

if [[ " $STAGES " == *" e3 "* ]]; then
  for v in "${todo[@]}"; do
    run_name=$(run_name_for "$v")
    attn_flags "$v"
    summary="$RUNS_DIR/$run_name/summary.json"
    if python -c "import json,sys; sys.exit(0 if 'bleu' in json.load(open('$summary')) else 1)" 2>/dev/null; then
      log "e3 $v: $RUNS_DIR/$run_name already done, skipping"
      continue
    fi
    log "e3 $v -> $RUNS_DIR/$run_name"
    if run "e3_$run_name" python -u -m project.train_iwslt "${flags[@]}" --fused --epochs "$EPOCHS" --resume \
        --runs-dir "$RUNS_DIR" "${E3_EXTRA[@]}"; then
      log "e3 $v done: $(python -c "import json; s=json.load(open('$summary')); print(f\"val loss {s['final_val_loss']}, BLEU {s.get('bleu')}\")")"
    fi
  done
fi

# --- e3eval: bigger eval from the checkpoints -------------------------------------------------
if [[ " $STAGES " == *" e3eval "* ]]; then
  for v in "${todo[@]}"; do
    run_dir="$RUNS_DIR/$(run_name_for "$v")"
    if [ ! -f "$run_dir/ckpt.npz" ] || ! grep -q '"bleu"' "$run_dir/summary.json" 2>/dev/null; then
      log "e3eval $v: no finished run in $run_dir, skipping"; continue
    fi
    if [ -f "$run_dir/eval_test$EVAL_N.json" ]; then log "e3eval $v: already done"; continue; fi
    log "e3eval $v ($EVAL_N test sentences)"
    if run "e3eval_$(basename "$run_dir")" python -u -m project.eval_iwslt "$run_dir" --bleu-samples "$EVAL_N"; then
      log "e3eval $v done: $(python -c "import json; s=json.load(open('$run_dir/eval_test$EVAL_N.json')); print(f\"full val loss {s['val_loss']}, BLEU {s['bleu']} {s['bleu_ci95']}\")")"
    fi
  done
fi

# --- figures ----------------------------------------------------------------------------
if [[ " $STAGES " =~ " e1 "|" e2 "|" e3 "|" e3eval " ]]; then
  run plots python -m project.plot_results --results "$OUT" --runs "$RUNS_DIR" --epochs "$EPOCHS" --eval-n "$EVAL_N" --out "$FIG_DIR" "${PLOT_EXTRA[@]}"
  log "figures -> $FIG_DIR"
fi

if [ ${#failed[@]} -eq 0 ]; then log "all done"; else log "done, but these failed: ${failed[*]}"; fi
