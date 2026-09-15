#!/bin/bash
# Run the autotuner budget study inside ONE exclusive SLURM allocation.
#
# The study is a long sequence of timed runs, so it is only meaningful if
# nothing else is on the node for its whole duration. Splitting it across
# several jobs would put different budgets on differently-loaded nodes and the
# budget axis would pick up that difference as if it were a real effect.
#
#   sbatch harness/submit_autotune_study.sh
#   sbatch --export=ALL,BUDGETS=10,50,200,REPEATS=1 harness/submit_autotune_study.sh
#
# Defaults target RCE (rce.iiit.ac.in). For Ada, see the header block below --
# note Ada's QoS `low` caps you at 10 of 40 CPUs and one job, so --exclusive
# will not be granted there and the numbers are not whole-node numbers.

#SBATCH --job-name=gt-autotune-study
#SBATCH --partition=debug
#SBATCH --qos=normal
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=2-00:00:00
#SBATCH --output=results/autotune/slurm-%j.out
#SBATCH --error=results/autotune/slurm-%j.err

# --- Ada instead of RCE -----------------------------------------------------
# Replace the four #SBATCH lines above with:
#   #SBATCH --partition=long
#   #SBATCH --account=research
#   #SBATCH --qos=low
#   #SBATCH --cpus-per-task=10
# and set OMP_THREADS=10 below. Ada's QoS low is one job, 10 CPUs, priority 0,
# and allocations land on a single socket -- fine for development, not for a
# result you intend to publish.
# ---------------------------------------------------------------------------

set -euo pipefail

REPO="${REPO:-$HOME/agentic-graphit-scheduling}"
GRAPHIT="${GRAPHIT:-$REPO/graphit}"
VENV="${VENV:-$HOME/otenv}"
BUDGETS="${BUDGETS:-10,100,500,1000}"
REPEATS="${REPEATS:-3}"
MODE="${MODE:-prefix}"
BENCH_REPS="${BENCH_REPS:-10}"
# Cap on any single tuner process, so one pathological run cannot eat the
# allocation. Runs cut short are recorded as truncated, not silently averaged.
STOP_AFTER="${STOP_AFTER:-43200}"
# The benchmark graph. rmat10 and monaco are correctness fixtures and fit in
# cache -- see the README. Build it once with harness/gen_benchmark_graph.cc.
GRAPH_TC="${GRAPH_TC:-$REPO/graphs/rmat18_sym.el}"
GRAPH_SSSP="${GRAPH_SSSP:-$REPO/graphs/rmat18_sym.wel}"

cd "$REPO"
mkdir -p results/autotune

echo "=== node ==="
hostname; nproc
lscpu | grep -E "^(Model name|Socket|Core|Thread|NUMA node\(s\))" || true
echo "=== allocation ==="
echo "job ${SLURM_JOB_ID:-none} on ${SLURM_JOB_NODELIST:-local}, exclusive=${SLURM_JOB_QOS:-?}"

# RCE's python/3.12.5 module is built WITHOUT sqlite3, which OpenTuner needs for
# its results database. /usr/bin/python3.11 has sqlite3 but no pip, so the venv
# must be created from it.
if [ ! -x "$VENV/bin/python" ]; then
  echo "ERROR: no venv at $VENV. Create it once:"
  echo "  /usr/bin/python3.11 -m venv $VENV"
  echo "  $VENV/bin/pip install opentuner matplotlib"
  exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -c "import sqlite3, opentuner" || {
  echo "ERROR: the venv is missing sqlite3 or opentuner"; exit 1; }

# Pin the thread count for BOTH tuning and verification. Left unset, OpenMP
# grabs every visible hardware thread, which is not reproducible and makes the
# tuning and verification numbers incomparable.
export OMP_NUM_THREADS="${OMP_THREADS:-$(nproc)}"
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"

# SSSP needs a weighted edge list; derive one deterministically if absent.
if [ ! -f "$GRAPH_TC" ]; then
  echo "ERROR: no benchmark graph at $GRAPH_TC"
  echo "  Build the generator and make one (see README):"
  echo "    g++ -std=gnu++1y -O3 -fopenmp -I $GRAPHIT/src/runtime_lib \\"
  echo "        -I $GRAPHIT/src/runtime_lib/infra_gapbs \\"
  echo "        harness/gen_benchmark_graph.cc -o gen_benchmark_graph"
  echo "    mkdir -p $REPO/graphs && ./gen_benchmark_graph -g 18 -k 16 -s -e $GRAPH_TC"
  exit 1
fi
if [ ! -f "$GRAPH_SSSP" ]; then
  echo "=== deriving the weighted graph for SSSP ==="
  python harness/autotune_study.py --make-weighted "$GRAPH_TC" --dry-run >/dev/null
fi

echo "=== parser selftest ==="
python harness/autotune_study.py --selftest

echo "=== patching the autotuner (idempotent, keeps a .orig) ==="
python harness/autotune_study.py --patch-tuner --graphit-root "$GRAPHIT" --estimate

echo "=== calibrating cost on this node ==="
python harness/autotune_study.py \
  --graphit-root "$GRAPHIT" --graph-tc "$GRAPH_TC" --graph-sssp "$GRAPH_SSSP" \
  --budgets "$BUDGETS" --repeats "$REPEATS" --mode "$MODE" --calibrate

echo "=== sweep ==="
python harness/autotune_study.py \
  --graphit-root "$GRAPHIT" \
  --graph-tc "$GRAPH_TC" --graph-sssp "$GRAPH_SSSP" \
  --budgets "$BUDGETS" --repeats "$REPEATS" --mode "$MODE" \
  --bench-reps "$BENCH_REPS" --stop-after "$STOP_AFTER" \
  --omp-threads "$OMP_NUM_THREADS"

echo "=== done ==="
echo "results in $REPO/results/autotune/ -- read summary.md first"
