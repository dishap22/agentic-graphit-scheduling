"""Study how GraphIt's OpenTuner autotuner behaves as a function of its search
budget, for triangle counting and SSSP.

The question this answers: if you give the autotuner 10, 100, 500 or 1000
tuning turns, how good is the schedule it finds, and how long did you wait for
it?  Both halves matter -- the autotuner is only worth its cost if the curve
has a knee, and locating the knee is the point.

    python3 harness/autotune_study.py --estimate       # cost projection, no tuning
    python3 harness/autotune_study.py                  # the real sweep
    python3 harness/autotune_study.py --algos tc       # one algorithm

LINUX ONLY.  graphit_autotuner.py shells out to `rm`, `numactl` and g++, and
the generated C++ needs a 64-bit toolchain.  --estimate and --dry-run work
anywhere, so the plan can be checked on the laptop before the cluster run.

WHAT A "TURN" IS
    OpenTuner's --test-limit: one compile-and-run of one candidate schedule.
    Each turn costs a graphitc invocation + a g++ -O3 compile + the program
    run, and the g++ compile dominates.  Budget accordingly, and run
    --estimate first.

TWO MODES
    prefix (default)
        Run the tuner ONCE per repeat with --test-limit = max(budgets), and
        read the smaller budgets off the prefix of that run's trajectory.
        This is legitimate: --test-limit only decides when OpenTuner stops, it
        is not visible to the search techniques, so the first 100 turns of a
        1000-turn run are drawn from the same process as a 100-turn run.
        Costs sum(budgets)/max(budgets) less -- 1610 turns become 1000.
    independent
        A separate tuner process per budget.  Does not lean on the prefix
        argument, and costs ~1.6x more for these budgets.  Use it if a
        reviewer objects to the above.

WHY THE TUNER'S OWN "BEST TIME" IS NOT THE ANSWER
    It is the minimum of N noisy measurements, so it is biased low by
    construction, and the bias GROWS with N -- which is the very axis being
    studied.  Taking it at face value manufactures a budget effect out of
    noise.  So every best-of-budget schedule is re-timed afterwards in a
    clean repeated measurement (the `verified_*` columns) and the summary
    ranks on those.  Both numbers are logged; the gap between them is itself
    worth reporting.

OUTPUT   results/autotune/
    manifest.json      machine, tool versions, file hashes, the exact argv
    runs/*.json        per tuner process: full per-turn trajectory
    runs/*.log         the raw stdout+stderr of that process
    knob_probe.json    which knobs actually change the generated code, per algo
    bench.json         the clean re-timings
    summary.csv        one row per (algo, budget, repeat)
    summary.md         the readable version, with the caveats attached
    budget_curve.png   quality and cost against budget (needs matplotlib)

Interrupted sweeps resume: a completed run's JSON is not recomputed unless
--force.  Run the whole thing inside one exclusive allocation.
"""
import argparse
import ast
import csv
import datetime
import hashlib
import json
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
ALGO_DIR = os.path.join(HERE, "algos")
OUT = os.path.join(ROOT, "results", "autotune")
RUNS = os.path.join(OUT, "runs")

DEFAULT_GRAPHIT = os.path.join(ROOT, "graphit")
DEFAULT_BUDGETS = [10, 100, 500, 1000]

# Matches graphit_autotuner.py's own parallel compile line after the Cilk->OpenMP
# fix (see --patch-tuner), and bench.py's.  Keep the three in step or the
# verification numbers stop being comparable to the tuning numbers.
BENCH_CXX = ["g++", "-std=gnu++1y", "-DOPENMP", "-fopenmp", "-O3"]

# parse_running_time() returns this sentinel when the program printed no
# "elapsed time" line at all.  A turn scored 10000 is a BROKEN turn, not a slow
# one, and must not be mixed in with real measurements.
NO_TIMING_SENTINEL = 10000.0

ALGOS = {
    "tc": {
        "gt": "tc.gt",
        "upstream": "graphit/apps/tc.gt",
        "graph_kind": "unweighted",
        "in_program_trials": 3,
        "notes": [
            "tc.gt times edges.relabel() INSIDE the timed region, between startTimer()"
            " and stopTimer(), so part of every measurement is work the s1 schedule"
            " cannot touch. MEASURED on RCE node07 with the 2^18 R-MAT: Relabel 0.032s"
            " against elapsed 2.534s = 1.3%. Small enough to ignore, but re-measure if"
            " the graph changes -- relabel is skipped entirely when average degree < 10"
            " (see worthLabelling in intrinsics.h), so it is 0% on small test graphs.",
            "TC REQUIRES a symmetric SERIALIZED graph (.sg), not a text edge list."
            " builtin_loadEdgesFromFile uses CLBase(filename), which leaves symmetrize_"
            " false, so MakeGraphFromEL always builds a DIRECTED CSRGraph no matter that"
            " the file lists both (u,v) and (v,u). RelabelByDegree then exits -11"
            " (shell code 245) with 'Cannot relabel directed graph'. Only"
            " ReadSerializedGraph carries the directed flag from the file, so generate"
            " with gen_benchmark_graph -s -b out.sg. A small .el appears to work only"
            " because worthLabelling short-circuits below average degree 10.",
            "The knob that matters most for TC is configIntersection on label s2"
            " (NaiveIntersection / HiroshiIntersection / MultiskipIntersection /"
            " CombinedIntersection). The stock autotuner does not tune it -- its"
            " manipulator has no such parameter. So for TC this study measures the"
            " autotuner searching around the interesting axis, not along it.",
            "Triangle counting expects a symmetric graph. A directed edge list will"
            " still run and be timed, but the triangle count is not meaningful.",
        ],
    },
    "sssp": {
        "gt": "sssp_benchmark.gt",
        "upstream": "graphit/autotune/apps/sssp_benchmark.gt",
        "graph_kind": "weighted",
        "in_program_trials": 5,
        "notes": [
            "sssp_benchmark.gt is Bellman-Ford over a frontier (applyModified), not"
            " delta-stepping. It has no priority queue, so the tuner's `delta` and"
            " `bucket_update_strategy` parameters have nothing to bind to. They are"
            " searched anyway -- knob_probe.json measures how much of the budget that"
            " burns. For the delta-stepping variant point --algo-file at"
            " graphit/autotune/apps/sssp_delta_stepping.gt instead.",
            "The source vertex is hardcoded to 14 in the .gt file, so the graph needs"
            " at least 15 vertices, and only the component reachable from vertex 14"
            " is actually timed.",
            "Needs a WEIGHTED edge list (.wel, lines of 'src dst weight'). Use"
            " --make-weighted to derive one from an unweighted .el if you have none.",
        ],
    },
}

# The tuner's manipulator, mirrored so the knob probe can enumerate it. Keep in
# sync with GraphItTuner.manipulator(); the probe prints both so a drift shows up.
KNOB_VALUES = {
    "direction": ["SparsePush", "DensePull", "SparsePush-DensePull", "DensePush-SparsePush"],
    "parallelization": ["dynamic-vertex-parallel"],
    "numSSG": [1, 2, 8, 24],
    "NUMA": ["serial", "static-parallel"],
    "DenseVertexSet": ["boolean-array", "bitvector"],
    "delta": [1, 2, 1000, 800000],
    "bucket_update_strategy": ["eager_priority_update", "eager_priority_update_with_merge",
                               "lazy_priority_update"],
}
# Two base configs, and BOTH are needed. write_cfg_to_schedule only emits the
# numSSG, DenseVertexSet and NUMA commands when the direction is DensePull or
# SparsePush-DensePull, so probing those knobs from a SparsePush base tests
# nothing -- the command never appears in the schedule and the codegen is
# trivially identical. A knob is dead only if it is dead under BOTH bases.
# The DensePull base uses numSSG 2 because NUMA additionally requires numSSG > 1.
PROBE_BASES = {
    "SparsePush": {
        "direction": "SparsePush",
        "parallelization": "dynamic-vertex-parallel",
        "numSSG": 1,
        "NUMA": "serial",
        "DenseVertexSet": "boolean-array",
        "delta": 1,
        "bucket_update_strategy": "lazy_priority_update",
    },
    "DensePull": {
        "direction": "DensePull",
        "parallelization": "dynamic-vertex-parallel",
        "numSSG": 2,
        "NUMA": "serial",
        "DenseVertexSet": "boolean-array",
        "delta": 1,
        "bucket_update_strategy": "lazy_priority_update",
    },
}


def die(msg):
    sys.exit("ERROR: " + msg)


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short(digest):
    return digest[:12]


def run_cmd(args, cwd=None, timeout=120, env=None):
    """Capture a short command. Returns (returncode, combined output)."""
    try:
        p = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True,
                           errors="replace", timeout=timeout, env=env)
        return p.returncode, p.stdout
    except FileNotFoundError:
        return 127, "not found: " + str(args[0])
    except subprocess.TimeoutExpired:
        return 124, "timed out after {0}s".format(timeout)


def graphit_commit(graphit_root):
    """The GraphIt commit, or an honest marker that there is no way to tell."""
    if not os.path.isdir(os.path.join(graphit_root, ".git")):
        return "UNKNOWN: {0} is not a git checkout (no .git), so the GraphIt "                "version cannot be determined from it".format(graphit_root)
    rc, out = run_cmd(["git", "-C", graphit_root, "rev-parse", "HEAD"], timeout=30)
    return out.strip() if rc == 0 else "UNKNOWN: git rev-parse failed"


def machine_info():
    _, lscpu = run_cmd(["lscpu"], timeout=20)
    model = ""
    for line in (lscpu or "").splitlines():
        if line.lower().startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    _, gccv = run_cmd(["g++", "--version"], timeout=20)
    _, pyv = run_cmd([sys.executable, "--version"], timeout=20)
    return {
        "hostname": platform.node(),
        "system": platform.platform(),
        "cpu_model": model,
        "logical_cpus": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "(unset)"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "(not under slurm)"),
        "gcc": (gccv or "").splitlines()[0] if gccv else "(missing)",
        "python": (pyv or "").strip(),
        "numactl": shutil.which("numactl") or "(MISSING)",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# preflight: the autotuner as shipped does not run on a modern host
# ---------------------------------------------------------------------------

# (description, matcher, replacement) applied line by line to graphit_autotuner.py.
# 1-3 are defects in GraphIt that follow the repo to every machine. 4 is
# host-specific and only applied when numactl is genuinely absent.
TUNER_PATCHES = [
    ("python2 print statement (file will not parse under python3)",
     re.compile(r'^(\s*)print "input graph: " \+ self\.args\.graph\s*$'),
     r'\1print("input graph: " + self.args.graph)'),
    ("calls `python`, which Ubuntu 22.04+ and Rocky 8 do not ship",
     re.compile(r"^(\s*compile_graphit_cmd = )'python '"),
     r"\1'python3 '"),
    ("hardcodes -DCILK -fcilkplus; Cilk Plus was removed in GCC 8",
     re.compile(r"^(\s*compile_cpp_cmd = par_compiler \+ ' -std=gnu\+\+1y )-DCILK -fcilkplus"),
     r"\1-DOPENMP -fopenmp"),
    # run_precompiled() ends with:
    #     elif run_result['returncode'] != 0:
    #         if killed_process_report_runtime_limit == 1 and stderr == 'Killed\n':
    #             return Result(time=runtime_limit)
    #         else:
    #             print(str(run_result)); exit()
    # so ANY candidate that exits nonzero for a reason other than the OOM killer
    # terminates the entire tuning run. A segfaulting schedule is a bad
    # schedule, not a reason to abandon the search -- observed on tc.gt, where
    # DensePush-SparsePush segfaults (returncode 245 = 256-11 = SIGSEGV) and
    # killed the tuner on turn 1. Score it worst-possible and carry on, which is
    # what the timeout branch immediately above already does.
    # Indentation is load-bearing: the other exit() in this file, in
    # write_par_schedule, sits at 12 spaces and must not be touched.
    ("a crashing candidate calls exit() and kills the whole tuning run",
     re.compile(r"^ {16}exit\(\)\s*$"),
     "                return opentuner.resultsdb.models.Result("
     "time=self.args.runtime_limit)"),
]
NUMACTL_PATCH = (
    "prefixes the run with `numactl -i all`, which is not installed here",
    re.compile(r"^(\s*run_cmd = )'numactl -i all \./test '"),
    r"\1'./test '",
)


def tuner_patch_status(tuner_py, want_numactl_patch):
    """Return (needed, applied) lists of patch descriptions."""
    with open(tuner_py, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    patches = list(TUNER_PATCHES) + ([NUMACTL_PATCH] if want_numactl_patch else [])
    needed = []
    for desc, pat, _ in patches:
        if any(pat.match(ln) for ln in lines):
            needed.append(desc)
    return needed


def patch_tuner(tuner_py, want_numactl_patch):
    orig = tuner_py + ".orig"
    with open(tuner_py, encoding="utf-8") as fh:
        text = fh.read()
    if not os.path.exists(orig):
        with open(orig, "w", encoding="utf-8") as fh:
            fh.write(text)
        print("  kept original as " + orig)
    patches = list(TUNER_PATCHES) + ([NUMACTL_PATCH] if want_numactl_patch else [])
    lines = text.splitlines()
    applied = []
    for desc, pat, repl in patches:
        hits = 0
        for i, ln in enumerate(lines):
            if pat.match(ln):
                lines[i] = pat.sub(repl, ln)
                hits += 1
        if hits:
            applied.append("{0} (x{1})".format(desc, hits))
    with open(tuner_py, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return applied


def probe_tuner_flags(tuner_py, autotune_dir):
    """Ask the tuner which OpenTuner flags it accepts. Returns a set of flags."""
    rc, out = run_cmd([sys.executable, tuner_py, "--help"], cwd=autotune_dir, timeout=120)
    if rc != 0 and "--test-limit" not in (out or ""):
        return set(), out
    return set(re.findall(r"--[a-z0-9][a-z0-9-]+", out or "")), out


def preflight(graphit_root, tuner_py, algos, need_graphs=True):
    problems, warnings = [], []

    if os.name != "posix":
        problems.append(
            "this needs a POSIX host: the autotuner shells out to `rm` and g++.\n"
            "    Use --estimate or --dry-run here, and run the sweep on the cluster.")
    if not shutil.which("g++"):
        problems.append("g++ not on PATH")
    if not os.path.exists(tuner_py):
        problems.append("missing autotuner: " + tuner_py)
    for sub in ("build/bin/graphitc.py", "build/lib/libgraphitlib.a", "include", "src/runtime_lib"):
        p = os.path.join(graphit_root, sub)
        if not os.path.exists(p):
            problems.append("missing " + p + "  (build GraphIt first: see README)")

    for name in algos:
        spec = ALGOS[name]
        gt = os.path.join(ALGO_DIR, spec["gt"])
        if not os.path.exists(gt):
            problems.append("missing algorithm file " + gt)
            continue
        with open(gt, encoding="utf-8") as fh:
            src = fh.read()
        # The tuner hardcodes label "s1" in every scheduling command it writes.
        # Without that label GraphIt silently ignores the whole schedule and the
        # study would measure 1000 identical runs of the default program.
        if "#s1#" not in src:
            problems.append(gt + " has no #s1# label; graphit_autotuner.py writes"
                                 " every command against \"s1\" and GraphIt ignores"
                                 " commands for labels that do not exist, without"
                                 " erroring. The run would silently tune nothing.")
        g = spec.get("graph")
        if not need_graphs:
            continue          # the knob probe only compiles; it never runs anything
        if not g or not os.path.exists(g):
            problems.append("no graph for algo '{0}': pass --graph-{0} /path/to/graph".format(name))
        elif spec["graph_kind"] == "weighted":
            with open(g, encoding="utf-8", errors="replace") as fh:
                first = ""
                for line in fh:
                    if line.strip():
                        first = line.strip()
                        break
            if len(first.split()) < 3:
                problems.append(
                    "{0} looks unweighted (first data line {1!r}) but {2} loads a"
                    " weighted edgeset. Use --make-weighted.".format(g, first, spec["gt"]))

    if os.path.exists(tuner_py):
        needed = tuner_patch_status(tuner_py, want_numactl_patch=not shutil.which("numactl"))
        if needed:
            problems.append(
                "graphit_autotuner.py is unpatched and will fail. Outstanding:\n      - "
                + "\n      - ".join(needed)
                + "\n    Run with --patch-tuner to apply these (keeps a .orig).")

    if not shutil.which("numactl"):
        warnings.append("numactl is missing; the run command loses its `-i all`"
                        " interleave. Memory placement is then first-touch, which"
                        " on a 2-socket box changes DensePull numbers. Say so in"
                        " the writeup.")
    if os.environ.get("OMP_NUM_THREADS") is None:
        warnings.append("OMP_NUM_THREADS is unset, so OpenMP takes every hardware"
                        " thread it can see. On a shared node that is not"
                        " reproducible. Set it, or use --omp-threads.")
    if not os.environ.get("SLURM_JOB_ID"):
        warnings.append("not inside a SLURM allocation. Timing on a login or shared"
                        " node produces numbers you cannot defend.")
    return problems, warnings


# ---------------------------------------------------------------------------
# running one tuner process and parsing its trajectory
# ---------------------------------------------------------------------------

CFG_KEYS = {"direction", "parallelization", "numSSG", "DenseVertexSet"}
RE_RUNNING_TIME = re.compile(r"^running time:\s*(\S+)")
RE_TIMED_OUT = re.compile(r"^Timed out after ([0-9.]+) seconds")
# The schedule the tuner echoes is exactly a 'schedule:' line plus program->
# calls. Matching those two shapes rather than "everything until schedule_0"
# means an interleaved log line cannot corrupt the captured schedule.
RE_SCHED_LINE = re.compile(r"^\s*(schedule:|program->)")


def parse_cfg_line(line):
    """The tuner does print(cfg) with an OpenTuner configuration dict, one per
    turn. That line is the only reliable marker that a new turn has started."""
    s = line.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        d = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return None
    if isinstance(d, dict) and CFG_KEYS.issubset(d.keys()):
        return d
    return None


class TrajectoryParser(object):
    """Turn the tuner's stdout into an ordered list of turns.

    Per turn the tuner prints, in order: the config dict, the schedule text,
    the literal line 'schedule_0', the two compile commands, then either
    'running time: X' or nothing at all (a turn that failed to compile leaves
    the process to die on an assert).  A turn with no time is recorded as such
    rather than dropped -- a budget spent on a turn that produced nothing is
    still a budget spent.
    """

    def __init__(self, t0):
        self.t0 = t0
        self.turns = []
        self._cur = None
        self._sched = None
        self._sched_done = False

    def _close(self, seconds, outcome, elapsed):
        if self._cur is None:
            return
        sched = "\n".join(self._sched) if self._sched else ""
        self._cur["schedule"] = sched
        self._cur["schedule_sha"] = short(sha256_text(sched))
        self._cur["seconds"] = seconds
        self._cur["outcome"] = outcome
        self._cur["wall_at_s"] = round(elapsed, 3)
        self.turns.append(self._cur)
        self._cur = None
        self._sched = None
        self._sched_done = False

    def feed(self, line, now):
        elapsed = now - self.t0
        cfg = parse_cfg_line(line)
        if cfg is not None:
            # A new config before the previous turn reported a time means the
            # previous turn produced no measurement.
            self._close(None, "no_measurement", elapsed)
            self._cur = {"index": len(self.turns) + 1, "cfg": cfg}
            self._sched = []
            self._sched_done = False
            return
        if self._cur is None:
            return
        stripped = line.strip()
        if not self._sched_done and stripped == "schedule_0":
            self._sched_done = True
            return
        m = RE_TIMED_OUT.match(stripped)
        if m:
            self._close(float(m.group(1)), "timeout", elapsed)
            return
        m = RE_RUNNING_TIME.match(stripped)
        if m:
            try:
                val = float(m.group(1))
            except ValueError:
                self._close(None, "unparseable_time", elapsed)
                return
            outcome = "no_timing" if val >= NO_TIMING_SENTINEL else "ok"
            self._close(val, outcome, elapsed)
            return
        if not self._sched_done and RE_SCHED_LINE.match(line):
            self._sched.append(line.rstrip())

    def finish(self, now):
        self._close(None, "incomplete", now - self.t0)
        return self.turns


def tuner_argv(tuner_py, spec, graph, test_limit, flags, a, db_path, label):
    argv = [sys.executable, tuner_py,
            "--algo_file", os.path.join(ALGO_DIR, spec["gt"]),
            "--graph", graph,
            "--enable_parallel_tuning", str(a.enable_parallel_tuning),
            "--enable_NUMA_tuning", str(a.enable_numa_tuning),
            "--enable_denseVertexSet_tuning", "1",
            "--max_num_segments", str(a.max_num_segments),
            "--runtime_limit", str(a.runtime_limit)]
    if "--test-limit" in flags:
        argv += ["--test-limit", str(test_limit)]
    else:
        die("this OpenTuner has no --test-limit, so 'turns' cannot be bounded."
            " Check `python3 graphit_autotuner.py --help`.")
    if a.stop_after and "--stop-after" in flags:
        argv += ["--stop-after", str(a.stop_after)]
    if "--database" in flags:
        argv += ["--database", db_path]       # per-run DB: no cross-run carryover
    if "--label" in flags:
        argv += ["--label", label]
    if "--no-dups" in flags:
        argv += ["--no-dups"]                 # duplicate-config warnings are spam
    if a.technique and "--technique" in flags:
        argv += ["--technique", a.technique]
    return argv


def execute_run(run_id, spec, graph, test_limit, tuner_py, graphit_root, flags, a, env):
    """Run one tuner process to completion, streaming and timestamping stdout."""
    workdir = os.path.join(graphit_root, "_atstudy_" + run_id)
    if os.path.isdir(workdir):
        shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir)
    log_path = os.path.join(RUNS, run_id + ".log")
    db_path = os.path.join(workdir, "tuner.db")
    argv = tuner_argv(tuner_py, spec, graph, test_limit, flags, a, db_path, run_id)

    t0 = time.time()
    parser = TrajectoryParser(t0)
    crash = None
    # stdout carries the tuner's own prints (config, schedule, running time);
    # stderr carries OpenTuner's logging. Keeping them apart stops a log line
    # landing in the middle of a schedule. stderr needs its own reader thread or
    # a chatty run fills the pipe buffer and deadlocks.
    err_path = os.path.join(RUNS, run_id + ".stderr.log")
    # buffering=1 (line buffered) so these logs are readable WHILE the run is in
    # flight. Without it Python holds ~8 KB back, and a live `tail` shows only
    # the explicitly flushed header -- indistinguishable from a hung tuner.
    with open(log_path, "w", encoding="utf-8", buffering=1) as log, \
            open(err_path, "w", encoding="utf-8", buffering=1) as errlog:
        log.write("# cwd: {0}\n# argv: {1}\n\n".format(workdir, " ".join(argv)))
        log.flush()
        proc = subprocess.Popen(argv, cwd=workdir, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True,
                                errors="replace", bufsize=1, env=env)

        def drain_stderr():
            for line in proc.stderr:
                errlog.write(line)

        err_thread = threading.Thread(target=drain_stderr, daemon=True)
        err_thread.start()
        try:
            for line in proc.stdout:
                log.write(line)
                parser.feed(line, time.time())
        except KeyboardInterrupt:
            proc.kill()
            raise
        finally:
            proc.stdout.close()
            rc = proc.wait()
            err_thread.join(timeout=10)
            proc.stderr.close()
    turns = parser.finish(time.time())
    wall = time.time() - t0
    if rc != 0:
        crash = "tuner exited {0} after {1} turns".format(rc, len(turns))

    final_cfg = None
    fc = os.path.join(workdir, "final_config.json")
    if os.path.exists(fc):
        try:
            with open(fc, encoding="utf-8") as fh:
                final_cfg = json.load(fh)
        except ValueError:
            pass

    if not a.keep_workdirs:
        shutil.rmtree(workdir, ignore_errors=True)

    return {
        "run_id": run_id,
        "argv": argv,
        "returncode": rc,
        "crash": crash,
        "wall_s": round(wall, 2),
        "requested_test_limit": test_limit,
        "turns_observed": len(turns),
        "final_config": final_cfg,
        "trajectory": turns,
        "log": os.path.relpath(log_path, ROOT),
    }


# ---------------------------------------------------------------------------
# reading budgets off a trajectory
# ---------------------------------------------------------------------------

# Knobs the tuner only writes into the schedule for a pull direction. Probing
# them from a push base shows nothing, and spending a turn on them while the
# direction is push is a wasted turn. Confirmed by the knob probe, not assumed.
GATED_ON_PULL = ("numSSG", "DenseVertexSet", "NUMA")
PULL_DIRECTIONS = ("DensePull", "SparsePush-DensePull")


def live_knobs_from_probe(probe, algo):
    """Knobs the probe measured as able to change this algorithm's codegen."""
    knobs = (probe.get("algos") or {}).get(algo)
    if not knobs:
        return None
    return {k for k, v in knobs.items() if not v.get("dead_for_this_algo")}


def effective_config(cfg, live):
    """Project a tuner config down to what can actually change the program.

    Two configs with the same projection compile to the same C++, so the tuner
    learned nothing from testing the second one. Counting distinct projections
    is therefore the honest measure of what a budget bought, as opposed to
    distinct_configs, which counts a changed `delta` as progress when `delta`
    provably cannot alter the generated code.
    """
    eff = {}
    for k, v in cfg.items():
        if k not in live:
            continue
        if k in GATED_ON_PULL and cfg.get("direction") not in PULL_DIRECTIONS:
            continue
        eff[k] = v
    return json.dumps(eff, sort_keys=True)


def budget_slice(turns, budget, live=None):
    """Everything the tuner knew after `budget` turns."""
    head = turns[:budget]
    if not head:
        return None
    measured = [t for t in head if t["outcome"] == "ok" and t["seconds"] is not None]
    row = {
        "budget": budget,
        "turns_used": len(head),
        "turns_measured": len(measured),
        "turns_failed": len(head) - len(measured),
        "wall_s": head[-1]["wall_at_s"],
        "distinct_configs": len({json.dumps(t["cfg"], sort_keys=True) for t in head}),
        "distinct_schedules": len({t["schedule_sha"] for t in head}),
    }
    if live:
        progs = {effective_config(t["cfg"], live) for t in head}
        row["distinct_programs"] = len(progs)
        row["turns_per_program"] = round(len(head) / float(len(progs)), 2)
    else:
        row["distinct_programs"] = None
        row["turns_per_program"] = None
    if not measured:
        row.update({"best_s": None, "best_turn": None, "wall_to_best_s": None,
                    "best_cfg": None, "best_schedule": None})
        return row
    best = min(measured, key=lambda t: t["seconds"])
    row.update({
        "best_s": best["seconds"],
        "best_turn": best["index"],
        "wall_to_best_s": best["wall_at_s"],
        "best_cfg": best["cfg"],
        "best_schedule": best["schedule"],
        "best_schedule_sha": best["schedule_sha"],
        # How much of the budget after the winner bought nothing.
        "wasted_turns_after_best": len(head) - best["index"],
    })
    return row


# ---------------------------------------------------------------------------
# knob probe: which parameters actually change the generated code
# ---------------------------------------------------------------------------

def write_schedule_for_cfg(cfg, tuner_module, default_schedule_file=""):
    """Produce the exact schedule text the tuner would write for this config, by
    calling the tuner's own writer. Importing rather than reimplementing keeps
    one source of truth; a reimplementation would silently drift."""
    inst = tuner_module.GraphItTuner.__new__(tuner_module.GraphItTuner)
    inst.args = argparse.Namespace(default_schedule_file=default_schedule_file)
    inst.use_NUMA = (cfg.get("NUMA") == "static-parallel"
                     and cfg["direction"] in ("DensePull", "SparsePush-DensePull")
                     and int(cfg.get("numSSG", 1)) > 1)
    inst.new_schedule_file_name = "schedule_0"
    inst.write_cfg_to_schedule(dict(cfg))
    with open("schedule_0", encoding="utf-8") as fh:
        return fh.read()


def graphitc_compile(graphit_root, algo_file, schedule_file, out_cpp, cwd):
    argv = [sys.executable, os.path.join(graphit_root, "build", "bin", "graphitc.py"),
            "-a", algo_file, "-f", schedule_file,
            "-i", os.path.join(graphit_root, "include"),
            "-l", os.path.join(graphit_root, "build", "lib", "libgraphitlib.a"),
            "-o", out_cpp]
    return run_cmd(argv, cwd=cwd, timeout=300)


def knob_probe(algos, graphit_root, tuner_py, a):
    """For each knob, hold everything else fixed, sweep that knob, and hash the
    generated C++. A knob that yields one distinct program for this algorithm is
    a knob the autotuner is spending turns on for nothing."""
    sys.path.insert(0, os.path.dirname(tuner_py))
    try:
        import graphit_autotuner as tuner_module
    except Exception as e:                                       # noqa: BLE001
        return {"error": "could not import graphit_autotuner ({0}: {1}). Is"
                         " OpenTuner installed, and is the file patched for"
                         " python3?".format(type(e).__name__, e)}

    workdir = os.path.join(graphit_root, "_atstudy_probe")
    shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir)
    cwd0 = os.getcwd()
    out = {"bases": PROBE_BASES,
           "method": "vary one knob, hold the rest at a base config, hash the"
                     " generated C++. Run under BOTH bases: numSSG,"
                     " DenseVertexSet and NUMA commands are only emitted for"
                     " DensePull directions, so a SparsePush-only probe would"
                     " call them dead when they are merely gated. A knob is"
                     " dead only if it produces one program under both bases.",
           "algos": {}}
    try:
        os.chdir(workdir)
        for name in algos:
            spec = ALGOS[name]
            algo_file = os.path.join(ALGO_DIR, spec["gt"])
            per_knob = {}
            for knob, values in KNOB_VALUES.items():
                per_base = {}
                for base_name, base_cfg in PROBE_BASES.items():
                    seen, detail = {}, []
                    for v in values:
                        cfg = dict(base_cfg)
                        cfg[knob] = v
                        try:
                            write_schedule_for_cfg(cfg, tuner_module)
                        except Exception as e:                   # noqa: BLE001
                            detail.append({"value": v,
                                           "error": "schedule writer: {0}".format(e)})
                            continue
                        rc, log = graphitc_compile(graphit_root, algo_file, "schedule_0",
                                                   "probe.cpp", workdir)
                        cpp = os.path.join(workdir, "probe.cpp")
                        if rc != 0 or not os.path.exists(cpp) or os.path.getsize(cpp) == 0:
                            # graphitc exits 0 with an empty file when it refuses
                            # a schedule, so size is the signal, not returncode.
                            detail.append({"value": v, "codegen_sha": None,
                                           "rejected": True, "log": (log or "")[-400:]})
                            continue
                        h = short(sha256_file(cpp))
                        seen[h] = seen.get(h, 0) + 1
                        detail.append({"value": v, "codegen_sha": h, "rejected": False})
                        os.remove(cpp)
                    per_base[base_name] = {
                        "values_tried": len(values),
                        "n_distinct_programs": len(seen),
                        "n_rejected": sum(1 for d in detail if d.get("rejected")),
                        "detail": detail,
                    }
                best = max(b["n_distinct_programs"] for b in per_base.values())
                per_knob[knob] = {
                    "n_distinct_programs_best_base": best,
                    "dead_for_this_algo": best <= 1,
                    # A knob live under one base and dead under the other is
                    # GATED, not dead: it only bites for some directions, so its
                    # real contribution to the space is conditional.
                    "gated": best > 1 and min(b["n_distinct_programs"]
                                              for b in per_base.values()) <= 1,
                    "per_base": per_base,
                }
            out["algos"][name] = per_knob
    finally:
        os.chdir(cwd0)
        if not a.keep_workdirs:
            shutil.rmtree(workdir, ignore_errors=True)
    return out


def print_probe(probe):
    """The decisive readout: how much of the tuner's search space is real here."""
    bases = sorted((probe.get("bases") or {}))
    for name, knobs in sorted((probe.get("algos") or {}).items()):
        print("\n  {0}".format(name))
        header = "    {0:<24}".format("knob")
        for b in bases:
            header += " {0:>13}".format("under " + b)
        print(header + "  verdict")
        print("    " + "-" * (26 + 14 * len(bases) + 34))
        for knob in sorted(knobs):
            v = knobs[knob]
            row = "    {0:<24}".format(knob)
            for b in bases:
                pb = v["per_base"][b]
                cell = "{0} prog".format(pb["n_distinct_programs"])
                if pb["n_rejected"]:
                    cell += "/{0}rej".format(pb["n_rejected"])
                row += " {0:>13}".format(cell)
            if v["dead_for_this_algo"]:
                verdict = "dead everywhere"
            elif v["gated"]:
                verdict = "REAL, but only for DensePull directions"
            else:
                verdict = "real"
            print(row + "  " + verdict)
        dead = [k for k in knobs if knobs[k]["dead_for_this_algo"]]
        gated = [k for k in knobs if knobs[k].get("gated")]
        if dead:
            print("    -> turns spent moving {0} cannot find anything".format(
                ", ".join(sorted(dead))))
        if gated:
            print("    -> {0} only bite under DensePull; under a push direction"
                  " they are wasted too".format(", ".join(sorted(gated))))


# ---------------------------------------------------------------------------
# verification: re-time the winners cleanly
# ---------------------------------------------------------------------------

def compile_and_time(graphit_root, algo_file, schedule_text, graph, reps, timeout,
                     workdir, tag, env, trials_expected):
    """graphitc -> g++ -> run `reps` times. Each run scores as the MIN of the
    program's own in-program trials, which is what parse_running_time() does, so
    these numbers are directly comparable to the tuner's."""
    os.makedirs(workdir, exist_ok=True)
    sched_file = os.path.join(workdir, tag + ".sched")
    cpp = os.path.join(workdir, tag + ".cpp")
    binary = os.path.join(workdir, tag + ".bin")
    with open(sched_file, "w", encoding="utf-8") as fh:
        fh.write(schedule_text)

    rc, log = graphitc_compile(graphit_root, algo_file, sched_file, cpp, workdir)
    if rc != 0 or not os.path.exists(cpp) or os.path.getsize(cpp) == 0:
        return {"error": "graphitc rejected the schedule: " + (log or "")[-500:]}
    codegen_sha = short(sha256_file(cpp))

    cxx = BENCH_CXX + ["-I", os.path.join(graphit_root, "src", "runtime_lib"),
                       cpp, "-o", binary]
    rc, log = run_cmd(cxx, cwd=workdir, timeout=900)
    if rc != 0:
        return {"codegen_sha": codegen_sha, "error": "g++ failed: " + (log or "")[-500:]}

    # Match graphit_autotuner.py's run_precompiled EXACTLY, which invokes
    # `numactl -i all ./test`. Without this the verification measures first-touch
    # placement while the tuning measured interleaved, so tuner_ms and
    # verified_median_s come from different machines in all but name -- measured
    # at ~9% on tc.gt on a 2-socket Xeon Gold 5317. If numactl is absent the
    # tuner does not use it either, so bare is still the matched choice.
    launcher = ["numactl", "-i", "all"] if shutil.which("numactl") else []
    run_argv = launcher + [binary, graph]
    scores = []
    for _ in range(reps):
        try:
            p = subprocess.run(run_argv, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, errors="replace",
                               timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            return {"codegen_sha": codegen_sha,
                    "error": "run timed out after {0}s".format(timeout)}
        if p.returncode != 0:
            return {"codegen_sha": codegen_sha,
                    "error": "exit {0}: {1}".format(p.returncode, p.stdout[-400:])}
        lines = [x.strip() for x in p.stdout.splitlines()]
        times = []
        for i, line in enumerate(lines):
            if "elapsed time" in line and i + 1 < len(lines):
                try:
                    times.append(float(lines[i + 1]))
                except ValueError:
                    pass
        if not times:
            return {"codegen_sha": codegen_sha,
                    "error": "no 'elapsed time' printed: " + p.stdout[-300:]}
        scores.append(min(times))

    for p in (cpp, binary):
        if os.path.exists(p):
            os.remove(p)
    return {
        "codegen_sha": codegen_sha,
        "compile_cmd": " ".join(cxx),
        "run_cmd": " ".join(run_argv),
        "reps": reps,
        "in_program_trials_seen": len(times),
        "in_program_trials_expected": trials_expected,
        "scores_s": scores,
        "min_s": min(scores),
        "median_s": statistics.median(scores),
        "mean_s": statistics.fmean(scores),
        "stdev_s": statistics.stdev(scores) if len(scores) > 1 else 0.0,
        "error": None,
    }


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

CSV_COLS = ["algo", "graph", "mode", "repeat", "budget", "turns_used", "turns_measured",
            "turns_failed", "tuning_wall_s", "tuner_best_s", "best_turn",
            "wall_to_best_s", "wasted_turns_after_best", "distinct_configs",
            "distinct_schedules", "distinct_programs", "turns_per_program",
            "verified_median_s", "verified_stdev_s",
            "baseline_median_s", "speedup_vs_default", "codegen_sha",
            "direction", "numSSG", "DenseVertexSet", "NUMA", "bucket_update_strategy",
            "delta", "verify_error"]


def write_csv(rows, path):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["algo"], x["budget"], x["repeat"])):
            w.writerow(r)


def fmt_ms(v):
    return "-" if v is None else "{0:.3f}".format(v * 1e3)


def write_summary_md(rows, probe, baselines, manifest, path):
    L = []
    w = L.append
    w("# Autotuner budget study\n")
    w("How GraphIt's OpenTuner autotuner behaves as the turn budget grows.")
    w("A *turn* is one `--test-limit` unit: one candidate schedule compiled and run.\n")
    m = manifest["machine"]
    w("- host `{0}` -- {1}, {2} logical CPUs".format(
        m["hostname"], m["cpu_model"] or "unknown CPU", m["logical_cpus"]))
    w("- `OMP_NUM_THREADS={0}`, numactl `{1}`, SLURM job `{2}`".format(
        m["omp_num_threads"], m["numactl"], m["slurm_job_id"]))
    w("- {0}, {1}".format(m["gcc"], m["python"]))
    w("- mode `{0}`, repeats {1}, verification reps {2}".format(
        manifest["args"]["mode"], manifest["args"]["repeats"], manifest["args"]["bench_reps"]))
    w("")

    w("## Read this before reading the table\n")
    w("`tuner_best_s` is the best time the tuner *observed*. It is the minimum of")
    w("N noisy samples, so it is biased low, and the bias grows with N -- the very")
    w("axis being studied. `verified_median_s` re-times that same schedule cleanly")
    w("({0} reps) and is the number to quote. Where the two diverge, the gap is the".format(
        manifest["args"]["bench_reps"]))
    w("tuner's selection bias, not a real speedup.\n")

    for algo in sorted({r["algo"] for r in rows}):
        arows = [r for r in rows if r["algo"] == algo]
        base = baselines.get(algo, {})
        w("## {0}\n".format(algo))
        w("Algorithm `{0}` (sha `{1}`), graph `{2}`.".format(
            ALGOS[algo]["gt"], short(manifest["algo_sha256"][algo]),
            os.path.basename(ALGOS[algo].get("graph") or "?")))
        if base.get("median_s"):
            w("No-schedule baseline: **{0} ms** (median of {1} reps, stdev {2} ms).\n".format(
                fmt_ms(base["median_s"]), base["reps"], fmt_ms(base["stdev_s"])))
        elif not base:
            w("No-schedule baseline: not measured (--no-verify), so nothing here is"
              " a speedup over anything.\n")
        else:
            w("No-schedule baseline: FAILED -- {0}\n".format(base.get("error")))

        w("| budget | turns used | tuning wall | tuner best (ms) | verified (ms) | "
          "speedup vs default | best found at turn | distinct programs |")
        w("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sorted(arows, key=lambda x: (x["budget"], x["repeat"])):
            w("| {0} | {1} | {2} | {3} | {4} | {5} | {6} | {7} |".format(
                r["budget"], r["turns_used"],
                "{0:.0f}s".format(r["tuning_wall_s"]) if r["tuning_wall_s"] else "-",
                fmt_ms(r["tuner_best_s"]), fmt_ms(r["verified_median_s"]),
                "{0:.2f}x".format(r["speedup_vs_default"]) if r["speedup_vs_default"] else "-",
                r["best_turn"] or "-",
                "{0} (of {1} turns)".format(r["distinct_programs"], r["turns_used"])
                if r["distinct_programs"] else r["distinct_configs"]))
        w("")

        pk = (probe.get("algos") or {}).get(algo)
        if pk:
            dead = [k for k, v in pk.items() if v["dead_for_this_algo"]]
            live = [k for k, v in pk.items() if not v["dead_for_this_algo"]]
            w("**Which knobs are real for {0}.** Varying one knob at a time and".format(algo))
            w("hashing the generated C++:\n")
            w("- changes the program: " + (", ".join("`{0}`".format(k) for k in sorted(live)) or "none"))
            w("- no effect at all: " + (", ".join("`{0}`".format(k) for k in sorted(dead)) or "none"))
            w("")
            w("Turns spent moving a knob in the second list cannot find anything.")
            w("See `knob_probe.json` for the per-value codegen hashes.\n")

        for n in ALGOS[algo]["notes"]:
            w("> {0}\n".format(n))

    w("## Caveats that apply to every row\n")
    for c in manifest.get("caveats", []):
        w("- " + c)
    w("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def make_plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                       # noqa: BLE001
        return False, "matplotlib unavailable ({0})".format(type(e).__name__)
    algos = sorted({r["algo"] for r in rows})
    if not algos:
        return False, "nothing to plot"
    fig, axes = plt.subplots(2, len(algos), figsize=(5.2 * len(algos), 7.2), squeeze=False)
    for col, algo in enumerate(algos):
        arows = [r for r in rows if r["algo"] == algo]
        budgets = sorted({r["budget"] for r in arows})

        ax = axes[0][col]
        for key, lbl, style in (("verified_median_s", "verified (clean re-time)", "-o"),
                                ("tuner_best_s", "tuner's own best", "--s")):
            xs, ys = [], []
            for b in budgets:
                vals = [r[key] for r in arows if r["budget"] == b and r[key]]
                if vals:
                    xs.append(b)
                    ys.append(statistics.median(vals) * 1e3)
            if xs:
                ax.plot(xs, ys, style, label=lbl)
        base = [r["baseline_median_s"] for r in arows if r.get("baseline_median_s")]
        if base:
            ax.axhline(base[0] * 1e3, color="#888", ls=":", lw=1.2, label="no schedule")
        ax.set_xscale("log")
        ax.set_xlabel("tuning turns (--test-limit)")
        ax.set_ylabel("runtime, ms")
        ax.set_title(algo + ": what the budget buys")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        ax = axes[1][col]
        xs, ys = [], []
        for b in budgets:
            vals = [r["tuning_wall_s"] for r in arows if r["budget"] == b and r["tuning_wall_s"]]
            if vals:
                xs.append(b)
                ys.append(statistics.median(vals) / 60.0)
        if xs:
            ax.plot(xs, ys, "-o", color="#c0504d")
        ax.set_xscale("log")
        ax.set_xlabel("tuning turns (--test-limit)")
        ax.set_ylabel("tuning wall clock, minutes")
        ax.set_title(algo + ": what the budget costs")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return True, path


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def make_weighted(src_el, dst_wel, max_weight, seed):
    """Derive a weighted edge list from an unweighted one. Deterministic, so the
    graph is reproducible from (src, max_weight, seed) alone."""
    rng = random.Random(seed)
    n = 0
    with open(src_el, encoding="utf-8", errors="replace") as fin, \
            open(dst_wel, "w", encoding="utf-8") as fout:
        for line in fin:
            parts = line.split()
            if len(parts) < 2:
                continue
            fout.write("{0} {1} {2}\n".format(parts[0], parts[1], rng.randint(1, max_weight)))
            n += 1
    return n


def estimate(algos, a):
    """Project the cost without tuning anything. The dominant term is the g++ -O3
    compile of GraphIt's generated C++, which is tens of seconds."""
    per_turn = a.assume_seconds_per_turn
    budgets = a.budgets
    print("\ncost projection (assuming {0:.0f}s per turn -- measure yours with"
          " --calibrate)".format(per_turn))
    print("-" * 72)
    total = 0.0
    for name in algos:
        if a.mode == "prefix":
            turns = max(budgets) * a.repeats
            how = "1 run of {0} turns x {1} repeats".format(max(budgets), a.repeats)
        else:
            turns = sum(budgets) * a.repeats
            how = "{0} runs ({1}) x {2} repeats".format(
                len(budgets), "+".join(str(b) for b in budgets), a.repeats)
        secs = turns * per_turn
        total += secs
        print("  {0:<6} {1:<38} {2:>6} turns  {3:>8.1f} h".format(
            name, how, turns, secs / 3600.0))
    verify = len(algos) * (len(budgets) * a.repeats + 1) * a.bench_reps * 2.0
    verify += len(algos) * (len(budgets) * a.repeats + 1) * 30.0
    total += verify
    print("  {0:<6} {1:<38} {2:>6}         {3:>8.1f} h".format(
        "verify", "clean re-timing of every winner", "-", verify / 3600.0))
    print("-" * 72)
    print("  TOTAL {0:.1f} hours ({1:.1f} days)".format(total / 3600.0, total / 86400.0))
    if a.mode == "independent":
        saved = (sum(budgets) - max(budgets)) / float(sum(budgets))
        print("\n  --mode prefix would cut this by {0:.0%}.".format(saved))
    print("\n  Trim with --budgets 10,50,200 or --repeats 1, and set --stop-after")
    print("  as a wall-clock guard so one bad run cannot eat the allocation.")
    print("  Calibrate the per-turn cost for real:  --calibrate\n")


def calibrate(algos, graphit_root, tuner_py, flags, a, env):
    """Run a handful of real turns to measure the per-turn cost on this host."""
    print("\ncalibrating: {0} turns per algorithm, for real\n".format(a.calibrate_turns))
    per = {}
    for name in algos:
        spec = ALGOS[name]
        run_id = "calib__" + name
        res = execute_run(run_id, spec, spec["graph"], a.calibrate_turns, tuner_py,
                          graphit_root, flags, a, env)
        n = max(1, res["turns_observed"])
        per[name] = res["wall_s"] / n
        print("  {0:<6} {1} turns in {2:.0f}s  ->  {3:.1f}s per turn".format(
            name, res["turns_observed"], res["wall_s"], per[name]))
        if res["crash"]:
            print("         NOTE: " + res["crash"])
    if per:
        a.assume_seconds_per_turn = statistics.fmean(per.values())
    estimate(algos, a)


# ---------------------------------------------------------------------------
# selftest: the stdout parser is the load-bearing piece and the cluster is a bad
# place to discover it is wrong. Runs anywhere, needs no toolchain.
# ---------------------------------------------------------------------------

SELFTEST_STDOUT = """\
input graph: /tmp/rmat10.wel
{'direction': 'SparsePush', 'parallelization': 'dynamic-vertex-parallel', \
'numSSG': 1, 'DenseVertexSet': 'boolean-array', 'delta': 7, \
'bucket_update_strategy': 'lazy_priority_update'}
schedule:
    program->configApplyDirection("s1", "SparsePush");
    program->configApplyParallelization("s1", "dynamic-vertex-parallel");
    program->configApplyPriorityUpdateDelta("s1", 7 );
    program->configApplyPriorityUpdate("s1", "lazy_priority_update" );
schedule_0
python3 ../build/bin/graphitc.py -a apps/x.gt -f schedule_0 -o test.cpp
g++ -std=gnu++1y -DOPENMP -fopenmp  -I ../src/runtime_lib/ -O3  test.cpp -o test
run_cmd: ./test /tmp/rmat10.wel  > test.out
run result: {'timeout': False, 'returncode': 0, 'stderr': '', 'time': 1.2}
running time: 0.0123
input graph: /tmp/rmat10.wel
{'direction': 'DensePull', 'parallelization': 'dynamic-vertex-parallel', \
'numSSG': 8, 'DenseVertexSet': 'bitvector', 'delta': 99, \
'bucket_update_strategy': 'lazy_priority_update'}
schedule:
    program->configApplyDirection("s1", "DensePull");
[    31s]    INFO opentuner.search.plugin.DisplayPlugin: tests=2, best=0.0123
    program->configApplyParallelization("s1", "dynamic-vertex-parallel");
    program->configApplyNumSSG("s1", "fixed-vertex-count", 8, "DensePull");
    program->configApplyDenseVertexSet("s1","bitvector", "src-vertexset", "DensePull");
schedule_0
running time: 0.0088
input graph: /tmp/rmat10.wel
{'direction': 'SparsePush-DensePull', 'parallelization': 'dynamic-vertex-parallel', \
'numSSG': 2, 'DenseVertexSet': 'boolean-array', 'delta': 5, \
'bucket_update_strategy': 'eager_priority_update'}
schedule:
    program->configApplyDirection("s1", "SparsePush");
schedule_0
fail to compile .gt file
input graph: /tmp/rmat10.wel
{'direction': 'DensePull', 'parallelization': 'dynamic-vertex-parallel', \
'numSSG': 24, 'DenseVertexSet': 'bitvector', 'delta': 3, \
'bucket_update_strategy': 'lazy_priority_update'}
schedule:
    program->configApplyDirection("s1", "DensePull");
schedule_0
Timed out after 300.0 seconds
running time: 300.0
input graph: /tmp/rmat10.wel
{'direction': 'SparsePush', 'parallelization': 'dynamic-vertex-parallel', \
'numSSG': 1, 'DenseVertexSet': 'boolean-array', 'delta': 7, \
'bucket_update_strategy': 'lazy_priority_update'}
schedule:
    program->configApplyDirection("s1", "SparsePush");
    program->configApplyParallelization("s1", "dynamic-vertex-parallel");
    program->configApplyPriorityUpdateDelta("s1", 7 );
    program->configApplyPriorityUpdate("s1", "lazy_priority_update" );
schedule_0
running time: 10000
"""


def selftest():
    p = TrajectoryParser(0.0)
    for i, line in enumerate(SELFTEST_STDOUT.splitlines(keepends=True)):
        p.feed(line, float(i))
    turns = p.finish(999.0)

    print("turns parsed: {0}".format(len(turns)))
    for t in turns:
        print("  #{0} {1:<16} {2!s:<9} dir={3:<22} sched={4}".format(
            t["index"], t["outcome"], t["seconds"], t["cfg"]["direction"],
            t["schedule_sha"]))

    fails = []

    def check(cond, msg):
        if not cond:
            fails.append(msg)

    check(len(turns) == 5, "expected 5 turns, got {0}".format(len(turns)))
    want = [("ok", 0.0123), ("ok", 0.0088), ("no_measurement", None),
            ("timeout", 300.0), ("no_timing", 10000.0)]
    for t, (o, s) in zip(turns, want):
        check(t["outcome"] == o and t["seconds"] == s,
              "turn {0}: got ({1}, {2}), want ({3}, {4})".format(
                  t["index"], t["outcome"], t["seconds"], o, s))
    if len(turns) >= 5:
        check("INFO" not in turns[1]["schedule"],
              "an OpenTuner log line leaked into a captured schedule")
        check("configApplyParallelization" in turns[1]["schedule"],
              "schedule lines after an interleaved log line were dropped")
        check(turns[0]["schedule"].startswith("schedule:"),
              "captured schedule lost its 'schedule:' header; graphitc would "
              "silently ignore every command in it")
        check(turns[0]["schedule_sha"] == turns[4]["schedule_sha"],
              "identical configs produced different schedule hashes")

        sl = budget_slice(turns, 5)
        check(sl["best_s"] == 0.0088,
              "best over 5 turns should be 0.0088, got {0}".format(sl["best_s"]))
        check(sl["turns_measured"] == 2,
              "only 2 of 5 turns are real measurements, got {0}".format(sl["turns_measured"]))
        check(sl["turns_failed"] == 3,
              "3 turns produced nothing usable, got {0}".format(sl["turns_failed"]))
        check(sl["distinct_configs"] == 4,
              "turns 1 and 5 share a config: expected 4 distinct, got {0}".format(
                  sl["distinct_configs"]))
        check(sl["wasted_turns_after_best"] == 3,
              "3 turns ran after the winner, got {0}".format(sl.get("wasted_turns_after_best")))

        print("\nbudget slices:")
        for b in (2, 3, 5):
            s = budget_slice(turns, b)
            print("  budget {0}: used={1} measured={2} failed={3} best={4} @turn {5}"
                  " distinct_cfg={6}".format(b, s["turns_used"], s["turns_measured"],
                                             s["turns_failed"], s["best_s"],
                                             s["best_turn"], s["distinct_configs"]))

    if fails:
        print("\nFAIL:\n  " + "\n  ".join(fails))
        return 1
    print("\nselftest OK -- trajectory parsing and budget slicing behave")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="Autotuner budget study for GraphIt (triangle counting, SSSP).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algos", nargs="+", default=["tc", "sssp"], choices=sorted(ALGOS),
                    help="which algorithms to study")
    ap.add_argument("--budgets", default=",".join(str(b) for b in DEFAULT_BUDGETS),
                    help="comma-separated turn budgets (default 10,100,500,1000)")
    ap.add_argument("--mode", choices=["prefix", "independent"], default="prefix",
                    help="prefix: one long run per repeat, budgets read off its"
                         " prefix (cheap). independent: one tuner process per budget")
    ap.add_argument("--repeats", type=int, default=3,
                    help="independent tuner runs per condition; OpenTuner's search"
                         " is stochastic, so 1 tells you nothing about variance")
    ap.add_argument("--graphit-root", default=DEFAULT_GRAPHIT)
    ap.add_argument("--graph-tc", default=None, help="unweighted edge list for tc")
    ap.add_argument("--graph-sssp", default=None, help="weighted edge list (.wel) for sssp")
    ap.add_argument("--make-weighted", metavar="SRC.el",
                    help="derive a weighted .wel from an unweighted .el and use it"
                         " for sssp; written next to SRC")
    ap.add_argument("--weight-max", type=int, default=255)
    ap.add_argument("--seed", type=int, default=20260915,
                    help="seeds the run ORDER and --make-weighted, not OpenTuner")

    ap.add_argument("--enable-parallel-tuning", type=int, default=1)
    ap.add_argument("--enable-numa-tuning", type=int, default=0,
                    help="off by default: NUMA schedules need numa.h, which RCE"
                         " and Ada do not have")
    ap.add_argument("--max-num-segments", type=int, default=24)
    ap.add_argument("--runtime-limit", type=float, default=300)
    ap.add_argument("--stop-after", type=float, default=None,
                    help="wall-clock guard per tuner process, seconds. A run cut"
                         " short is recorded as such, not silently averaged in")
    ap.add_argument("--technique", default=None, help="OpenTuner --technique override")
    ap.add_argument("--omp-threads", type=int, default=None,
                    help="set OMP_NUM_THREADS for tuning AND verification; they"
                         " must match or the comparison is meaningless")

    ap.add_argument("--bench-reps", type=int, default=10,
                    help="clean re-timings of each winning schedule")
    ap.add_argument("--bench-timeout", type=int, default=600)
    ap.add_argument("--no-probe", action="store_true", help="skip the knob probe")
    ap.add_argument("--probe-only", action="store_true",
                    help="run ONLY the knob probe and exit: compiles one .gt per"
                         " knob value and hashes the C++, so it needs no graph and"
                         " no g++ and takes a couple of minutes. Run this before"
                         " queueing a long sweep -- it says whether the tuner can"
                         " affect these algorithms at all")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip clean re-timing (leaves only the tuner's biased"
                         " self-reported numbers -- not recommended)")

    ap.add_argument("--estimate", action="store_true", help="print a cost projection and exit")
    ap.add_argument("--calibrate", action="store_true",
                    help="run a few real turns to measure per-turn cost, then estimate")
    ap.add_argument("--calibrate-turns", type=int, default=5)
    ap.add_argument("--assume-seconds-per-turn", type=float, default=25.0)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    ap.add_argument("--selftest", action="store_true",
                    help="check the stdout parser against synthetic tuner output"
                         " and exit; needs no toolchain, runs anywhere")
    ap.add_argument("--patch-tuner", action="store_true",
                    help="apply the fixes graphit_autotuner.py needs on a modern"
                         " host, keeping a .orig")
    ap.add_argument("--force", action="store_true", help="recompute completed runs")
    ap.add_argument("--keep-workdirs", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        sys.exit(selftest())

    try:
        a.budgets = sorted({int(b) for b in a.budgets.split(",") if b.strip()})
    except ValueError:
        die("--budgets must be comma-separated integers")
    if not a.budgets:
        die("--budgets is empty")

    graphit_root = os.path.abspath(a.graphit_root)
    autotune_dir = os.path.join(graphit_root, "autotune")
    tuner_py = os.path.join(autotune_dir, "graphit_autotuner.py")

    # graph resolution
    if a.make_weighted:
        src = os.path.abspath(a.make_weighted)
        if not os.path.exists(src):
            die("--make-weighted: no such file " + src)
        dst = os.path.splitext(src)[0] + ".wel"
        n = make_weighted(src, dst, a.weight_max, a.seed)
        print("wrote {0}".format(dst))
        print("  {0} edges, weights 1..{1}, seed {2}".format(n, a.weight_max, a.seed))
        # Terminal action. It was previously followed by the preflight, which
        # made a successful conversion print a wall of warnings about SLURM and
        # unbuilt toolchains that have nothing to do with converting a file.
        return
    ALGOS["tc"]["graph"] = os.path.abspath(a.graph_tc) if a.graph_tc else \
        os.path.join(graphit_root, "test", "graphs", "rmat10.el")
    ALGOS["sssp"]["graph"] = os.path.abspath(a.graph_sssp) if a.graph_sssp else None

    if a.patch_tuner:
        if not os.path.exists(tuner_py):
            die("no autotuner at " + tuner_py)
        applied = patch_tuner(tuner_py, want_numactl_patch=not shutil.which("numactl"))
        print("patched graphit_autotuner.py:")
        for x in applied:
            print("  - " + x)
        if not applied:
            print("  (nothing to do, already patched)")

    if a.estimate:
        estimate(a.algos, a)
        return

    problems, warnings = preflight(graphit_root, tuner_py, a.algos,
                                   need_graphs=not a.probe_only)
    for wmsg in warnings:
        print("WARNING: " + wmsg + "\n")
    if problems and not a.dry_run:
        die("preflight failed:\n  - " + "\n  - ".join(problems))
    if problems:
        print("(dry run) preflight would fail:\n  - " + "\n  - ".join(problems) + "\n")

    env = dict(os.environ)
    if a.omp_threads:
        env["OMP_NUM_THREADS"] = str(a.omp_threads)

    # The knob probe compiles .gt to C++ and hashes it. No graph, no g++, no
    # tuning -- a couple of minutes. Run it before queueing anything long: it
    # says whether the search space is real for these algorithms at all.
    if a.probe_only:
        os.makedirs(OUT, exist_ok=True)
        probe = knob_probe(a.algos, graphit_root, tuner_py, a)
        path = os.path.join(OUT, "knob_probe.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(probe, fh, indent=2)
        if probe.get("error"):
            die(probe["error"])
        print_probe(probe)
        print("\nwrote " + path)
        return

    flags, _helptext = (set(), "")
    if not a.dry_run:
        flags, _helptext = probe_tuner_flags(tuner_py, autotune_dir)
        if "--test-limit" not in flags:
            die("`graphit_autotuner.py --help` does not list --test-limit, so turns"
                " cannot be bounded. Is OpenTuner installed in this interpreter?")

    os.makedirs(RUNS, exist_ok=True)

    # build the job list
    jobs = []
    for name in a.algos:
        for rep in range(1, a.repeats + 1):
            if a.mode == "prefix":
                jobs.append((name, max(a.budgets), rep))
            else:
                for b in a.budgets:
                    jobs.append((name, b, rep))
    # Randomised order so machine drift (thermal, other users) does not line up
    # with the budget axis and masquerade as a budget effect.
    random.Random(a.seed).shuffle(jobs)

    print("plan: {0} tuner process(es), mode={1}, budgets={2}, repeats={3}".format(
        len(jobs), a.mode, a.budgets, a.repeats))
    for name, limit, rep in jobs:
        print("  {0:<6} --test-limit {1:<5} repeat {2}   graph {3}".format(
            name, limit, rep, os.path.basename(ALGOS[name].get("graph") or "?")))
    if a.dry_run:
        print("\ndry run: nothing executed")
        return
    if a.calibrate:
        calibrate(a.algos, graphit_root, tuner_py, flags, a, env)
        return

    manifest = {
        "argv": sys.argv,
        "args": vars(a),
        "machine": machine_info(),
        "graphit_root": graphit_root,
        # Only meaningful if graphit/ is its OWN repo. When it is a plain copy,
        # `git -C graphit` walks up and reports the PARENT repo's commit, which
        # would record this study against the wrong provenance entirely.
        "graphit_commit": graphit_commit(graphit_root),
        "tuner_sha256": sha256_file(tuner_py) if os.path.exists(tuner_py) else None,
        "tuner_patches_outstanding": tuner_patch_status(
            tuner_py, not shutil.which("numactl")) if os.path.exists(tuner_py) else None,
        "algo_sha256": {n: sha256_file(os.path.join(ALGO_DIR, ALGOS[n]["gt"])) for n in a.algos},
        "graph_sha256": {n: sha256_file(ALGOS[n]["graph"]) for n in a.algos
                         if ALGOS[n].get("graph") and os.path.exists(ALGOS[n]["graph"])},
        "opentuner_flags_seen": sorted(flags),
        "caveats": [
            "A turn is one --test-limit unit: one graphitc run, one g++ -O3 compile,"
            " one program run. The g++ compile dominates the wall clock, so"
            " 'tuning time' here is mostly compile time, not search time.",
            "tuner_best_s is a minimum over N noisy samples and is biased low, with"
            " the bias growing in N. Quote verified_median_s instead.",
            "OpenTuner's search is stochastic and its --test-limit is not visible to"
            " the search techniques, which is what makes --mode prefix valid.",
            "The tuner's `parallelization` parameter is a ONE-element enum"
            " (dynamic-vertex-parallel), so it is never actually searched.",
            "Built with -DOPENMP, not -DCILK: dynamic-vertex-parallel compiles to a"
            " STATIC OpenMP schedule and nested parallelism disappears. The"
            " parallelization knob is evaluated in a degraded form.",
            "Run order is randomised (--seed) so machine drift does not align with"
            " the budget axis.",
        ],
    }
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=str)

    # ---- knob probe ------------------------------------------------------
    # Runs FIRST, for two reasons: it tells you whether anything is tunable at
    # all before you spend hours finding out, and its results are what let the
    # trajectory below be projected onto the knobs that can actually change the
    # generated program.
    probe = {}
    if not a.no_probe:
        print("\nknob probe: which parameters actually change the generated code")
        probe = knob_probe(a.algos, graphit_root, tuner_py, a)
        with open(os.path.join(OUT, "knob_probe.json"), "w", encoding="utf-8") as fh:
            json.dump(probe, fh, indent=2)
        if probe.get("error"):
            print("  skipped: " + probe["error"])
        else:
            print_probe(probe)

    # ---- tuning ----------------------------------------------------------
    results = []
    for i, (name, limit, rep) in enumerate(jobs, 1):
        run_id = "{0}__{1}__t{2}__r{3}".format(name, a.mode, limit, rep)
        jpath = os.path.join(RUNS, run_id + ".json")
        if os.path.exists(jpath) and not a.force:
            with open(jpath, encoding="utf-8") as fh:
                results.append(json.load(fh))
            print("[{0}/{1}] {2}  (cached, --force to redo)".format(i, len(jobs), run_id))
            continue
        print("[{0}/{1}] {2}  running...".format(i, len(jobs), run_id), flush=True)
        res = execute_run(run_id, ALGOS[name], ALGOS[name]["graph"], limit, tuner_py,
                          graphit_root, flags, a, env)
        res.update({"algo": name, "repeat": rep, "mode": a.mode,
                    "graph": ALGOS[name]["graph"]})
        with open(jpath, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        results.append(res)
        ok = sum(1 for t in res["trajectory"] if t["outcome"] == "ok")
        print("          {0} turns ({1} measured) in {2:.0f}s{3}".format(
            res["turns_observed"], ok, res["wall_s"],
            "  [" + res["crash"] + "]" if res["crash"] else ""))

    # ---- budget rows -----------------------------------------------------
    rows = []
    for res in results:
        wanted = a.budgets if res["mode"] == "prefix" else [res["requested_test_limit"]]
        live = live_knobs_from_probe(probe, res["algo"]) if probe else None
        for b in wanted:
            sl = budget_slice(res["trajectory"], b, live=live)
            if sl is None:
                continue
            if sl["turns_used"] < b:
                # The run ended before reaching this budget. Keep the row, but say so.
                sl["truncated"] = True
            cfg = sl.get("best_cfg") or {}
            rows.append({
                "algo": res["algo"], "graph": os.path.basename(res["graph"]),
                "mode": res["mode"], "repeat": res["repeat"], "budget": b,
                "turns_used": sl["turns_used"], "turns_measured": sl["turns_measured"],
                "turns_failed": sl["turns_failed"], "tuning_wall_s": sl["wall_s"],
                "tuner_best_s": sl["best_s"], "best_turn": sl["best_turn"],
                "wall_to_best_s": sl["wall_to_best_s"],
                "wasted_turns_after_best": sl.get("wasted_turns_after_best"),
                "distinct_configs": sl["distinct_configs"],
                "distinct_schedules": sl["distinct_schedules"],
                "distinct_programs": sl["distinct_programs"],
                "turns_per_program": sl["turns_per_program"],
                "truncated": sl.get("truncated", False),
                "_schedule": sl.get("best_schedule"),
                "direction": cfg.get("direction"), "numSSG": cfg.get("numSSG"),
                "DenseVertexSet": cfg.get("DenseVertexSet"), "NUMA": cfg.get("NUMA"),
                "bucket_update_strategy": cfg.get("bucket_update_strategy"),
                "delta": cfg.get("delta"),
                "verified_median_s": None, "verified_stdev_s": None,
                "baseline_median_s": None, "speedup_vs_default": None,
                "codegen_sha": None, "verify_error": None,
            })

    # ---- verification ----------------------------------------------------
    baselines, bench = {}, {"baselines": {}, "schedules": {}}
    if not a.no_verify:
        print("\nverification: re-timing every winner cleanly, {0} reps each".format(a.bench_reps))
        vdir = os.path.join(graphit_root, "_atstudy_verify")
        for name in a.algos:
            spec = ALGOS[name]
            algo_file = os.path.join(ALGO_DIR, spec["gt"])
            print("  {0}: no-schedule baseline".format(name), flush=True)
            b = compile_and_time(graphit_root, algo_file, "", spec["graph"], a.bench_reps,
                                 a.bench_timeout, vdir, name + "_baseline", env,
                                 spec["in_program_trials"])
            b["reps"] = a.bench_reps
            baselines[name] = b
            bench["baselines"][name] = b
            print("       {0}".format("{0} ms".format(fmt_ms(b.get("median_s")))
                                      if not b.get("error") else "FAILED: " + b["error"][:120]))

        # One compile per distinct schedule, not per row.
        by_sched = {}
        for r in rows:
            if r["_schedule"]:
                by_sched.setdefault((r["algo"], sha256_text(r["_schedule"])), r["_schedule"])
        for n, ((name, sha), sched) in enumerate(sorted(by_sched.items()), 1):
            print("  [{0}/{1}] {2} schedule {3}".format(n, len(by_sched), name, short(sha)),
                  flush=True)
            res = compile_and_time(graphit_root, os.path.join(ALGO_DIR, ALGOS[name]["gt"]),
                                   sched, ALGOS[name]["graph"], a.bench_reps,
                                   a.bench_timeout, vdir, "s_" + short(sha), env,
                                   ALGOS[name]["in_program_trials"])
            res["schedule"] = sched
            bench["schedules"][name + "/" + short(sha)] = res
            for r in rows:
                if r["algo"] == name and r["_schedule"] and sha256_text(r["_schedule"]) == sha:
                    r["codegen_sha"] = res.get("codegen_sha")
                    r["verify_error"] = res.get("error")
                    if not res.get("error"):
                        r["verified_median_s"] = res["median_s"]
                        r["verified_stdev_s"] = res["stdev_s"]
                        base = baselines.get(name, {})
                        r["baseline_median_s"] = base.get("median_s")
                        if base.get("median_s"):
                            r["speedup_vs_default"] = round(
                                base["median_s"] / res["median_s"], 3)
            print("       {0}".format("{0} ms".format(fmt_ms(res.get("median_s")))
                                      if not res.get("error") else "FAILED: " + res["error"][:120]))
        if not a.keep_workdirs:
            shutil.rmtree(vdir, ignore_errors=True)
        with open(os.path.join(OUT, "bench.json"), "w", encoding="utf-8") as fh:
            json.dump(bench, fh, indent=2)

    # ---- report ----------------------------------------------------------
    for r in rows:
        r.pop("_schedule", None)
    write_csv(rows, os.path.join(OUT, "summary.csv"))
    write_summary_md(rows, probe, baselines, manifest, os.path.join(OUT, "summary.md"))
    made, detail = make_plot(rows, os.path.join(OUT, "budget_curve.png"))

    print("\n" + "=" * 86)
    print("{0:<6} {1:>7} {2:>7} {3:>10} {4:>12} {5:>12} {6:>9} {7:>7}".format(
        "algo", "budget", "rep", "tune s", "tuner ms", "verified ms", "vs def", "best@"))
    print("-" * 86)
    for r in sorted(rows, key=lambda x: (x["algo"], x["budget"], x["repeat"])):
        print("{0:<6} {1:>7} {2:>7} {3:>10} {4:>12} {5:>12} {6:>9} {7:>7}".format(
            r["algo"], r["budget"], r["repeat"],
            "{0:.0f}".format(r["tuning_wall_s"]) if r["tuning_wall_s"] else "-",
            fmt_ms(r["tuner_best_s"]), fmt_ms(r["verified_median_s"]),
            "{0:.2f}x".format(r["speedup_vs_default"]) if r["speedup_vs_default"] else "-",
            r["best_turn"] or "-"))
    print("=" * 86)
    print("\nwrote {0}".format(os.path.join(OUT, "summary.csv")))
    print("wrote {0}".format(os.path.join(OUT, "summary.md")))
    print("wrote {0}".format(os.path.join(OUT, "manifest.json")))
    print("wrote {0}/".format(RUNS))
    print("plot : {0}".format(detail if made else "skipped (" + detail + ")"))
    print("\nRead summary.md before quoting any number: the tuner's own best time")
    print("is biased low by selection, which is exactly what the budget axis")
    print("amplifies. The verified column is the one to report.")


if __name__ == "__main__":
    main()
