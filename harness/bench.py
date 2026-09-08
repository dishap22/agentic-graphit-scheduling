"""Compile and time the LLM-proposed schedules on Linux. Run this on the
machine described in harness/machine.json.

Everything it needs is already in the repo (results/codegen/*.cpp came from the
pilot), so this needs no API key and makes no network calls.

    python3 harness/bench.py                 # compile, time, write results, plot
    python3 harness/bench.py --reps 20       # more repetitions
    python3 harness/bench.py --dry-run       # show what it would do

Methodology matches graphit_autotuner.py exactly so the numbers are comparable
to an autotuner run on the same machine:
  * compile: g++ -std=gnu++1y -DOPENMP -fopenmp -I <runtime_lib> -O3
  * timing : each binary prints "elapsed time" 10 times; take the MIN, which is
             what the autotuner's parse_running_time() does.
We then repeat that whole measurement --reps times and report min / median /
mean / stdev across repetitions, because rmat10 is small enough that a single
measurement is mostly noise.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(ROOT, "results")
CODEGEN = os.path.join(RESULTS, "codegen")
PILOT = os.path.join(RESULTS, "pilot.jsonl")
# graphit/ is gitignored, so a fresh clone of this repo does NOT contain it.
# Point --graphit-root at your own GraphIt checkout, or override the two paths
# individually. These are module globals so main() can rebind them once.
DEFAULT_GRAPHIT_ROOT = os.path.join(ROOT, "graphit")
RUNTIME_LIB = os.path.join(DEFAULT_GRAPHIT_ROOT, "src", "runtime_lib")
DEFAULT_GRAPH = os.path.join(DEFAULT_GRAPHIT_ROOT, "test", "graphs", "rmat10.el")

BASE_CXX = ["g++", "-std=gnu++1y", "-DOPENMP", "-fopenmp", "-O3"]
NUMA_EXTRA = ["-lnuma", "-DNUMA"]

# Statuses whose codegen is a real, distinct program worth timing.
TIMEABLE = ("OK", "NO_OP_EQUALS_DEFAULT")


def die(msg):
    sys.exit("ERROR: " + msg)


def preflight(graph):
    problems = []
    if not shutil.which("g++"):
        problems.append("g++ not found on PATH")
    if not os.path.isdir(RUNTIME_LIB):
        problems.append("missing GraphIt runtime lib: " + RUNTIME_LIB
                        + "\n    (graphit/ is not part of this repo. Pass"
                          " --graphit-root /path/to/your/graphit)")
    if not os.path.exists(graph):
        problems.append("missing graph file: " + graph
                        + "\n    (pass --graph /path/to/rmat10.el)")
    if not os.path.exists(PILOT):
        problems.append("missing " + PILOT + " (run the pilot first, or git pull)")
    if not os.path.isdir(CODEGEN):
        problems.append("missing " + CODEGEN)
    if problems:
        die("\n  - ".join(["preflight failed:"] + problems))


def machine_info():
    def cmd(args):
        try:
            return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, timeout=10).stdout.strip()
        except Exception:                                       # noqa: BLE001
            return ""
    model = ""
    for line in cmd(["lscpu"]).splitlines():
        if line.lower().startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    return {
        "hostname": platform.node(),
        "system": platform.platform(),
        "cpu_model": model,
        "logical_cpus": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "(unset, OpenMP default)"),
        "gcc_version": cmd(["g++", "--version"]).splitlines()[0] if shutil.which("g++") else "",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def sha_of(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def load_trials():
    """Return trials that have timeable codegen, resolved to LOCAL paths.

    pilot.jsonl stores absolute Windows paths for cpp_file; those are
    meaningless here, so resolve by run_id against results/codegen/ instead.
    """
    trials = []
    seen_ids = set()
    with open(PILOT, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("status") not in TIMEABLE:
                continue
            rid = r.get("run_id")
            if not rid or rid in seen_ids:
                continue                      # dedupe re-runs appended to the log
            cpp = os.path.join(CODEGEN, rid + ".cpp")
            # Skip missing or empty codegen. GraphIt exits 0 with an empty
            # output file when it refuses a schedule value, so an empty .cpp
            # is a rejected schedule, not a program.
            if not os.path.exists(cpp) or os.path.getsize(cpp) == 0:
                continue
            seen_ids.add(rid)
            trials.append({
                "run_id": rid,
                "label": rid,
                "model": r.get("model", "?"),
                "effort": r.get("reasoning_effort", "?"),
                "status": r.get("status"),
                "schedule": (r.get("schedule_text") or "").strip(),
                "cpp": cpp,
            })
    # The no-schedule baseline is the reference point for every comparison.
    base = os.path.join(CODEGEN, "_baseline_bfs_benchmark.cpp")
    if os.path.exists(base):
        trials.insert(0, {
            "run_id": "graphit-default", "label": "graphit-default",
            "model": "graphit", "effort": "n/a", "status": "BASELINE",
            "schedule": "(no schedule: GraphIt defaults)", "cpp": base,
        })
    return trials


def compile_one(cpp, out, dry=False):
    """Compile, retrying with libnuma if the plain command fails on numa syms."""
    for extra in ([], NUMA_EXTRA):
        cmd = BASE_CXX + ["-I", RUNTIME_LIB, cpp, "-o", out] + extra
        if dry:
            return " ".join(cmd), ""
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace")
        if p.returncode == 0:
            return " ".join(cmd), ""
        last = p.stdout
        if "numa" not in last.lower():
            break                              # not a numa problem, do not retry
    return None, last[-1500:]


def time_one(binary, graph, reps, timeout):
    """Run the binary `reps` times; each run's score is the MIN of its 10
    in-program trials, matching the autotuner. Returns (scores, error)."""
    scores = []
    for _ in range(reps):
        try:
            p = subprocess.run([binary, graph], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return scores, "timed out after {0}s".format(timeout)
        if p.returncode != 0:
            return scores, "exit {0}: {1}".format(p.returncode, p.stdout[-400:])
        lines = [x.strip() for x in p.stdout.splitlines()]
        times = []
        for i, line in enumerate(lines):
            if "elapsed time" in line and i + 1 < len(lines):
                try:
                    times.append(float(lines[i + 1]))
                except ValueError:
                    pass
        if not times:
            return scores, "no 'elapsed time' in output: " + p.stdout[-300:]
        scores.append(min(times))
    return scores, None


def summarize(scores):
    return {
        "runs": len(scores),
        "min_s": min(scores),
        "median_s": statistics.median(scores),
        "mean_s": statistics.fmean(scores),
        "stdev_s": statistics.stdev(scores) if len(scores) > 1 else 0.0,
    }


def make_plot(rows, path, graph_name):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                      # noqa: BLE001
        return False, "matplotlib unavailable ({0})".format(type(e).__name__)

    ok = [r for r in rows if r.get("median_s") is not None]
    if not ok:
        return False, "nothing to plot"
    ok.sort(key=lambda r: r["median_s"])
    names = [r["label"] for r in ok]
    med = [r["median_s"] * 1000.0 for r in ok]
    err = [r["stdev_s"] * 1000.0 for r in ok]
    colors = ["#888888" if r["run_id"] == "graphit-default"
              else "#3b7dd8" if "opus" in r["model"]
              else "#d8703b" for r in ok]

    fig, ax = plt.subplots(figsize=(10, max(3.0, 0.42 * len(ok) + 1.6)))
    ax.barh(range(len(ok)), med, xerr=err, color=colors, height=0.62,
            error_kw={"elinewidth": 1, "ecolor": "#333333"})
    ax.set_yticks(range(len(ok)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("BFS time, ms (min of 10 in-program trials; bar = median across reps)")
    ax.set_title("GraphIt BFS on {0}: LLM-proposed schedules vs default".format(graph_name))
    base = next((r for r in ok if r["run_id"] == "graphit-default"), None)
    if base:
        ax.axvline(base["median_s"] * 1000.0, color="#888888", ls="--", lw=1)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return True, path


def main():
    ap = argparse.ArgumentParser(description="Time LLM-proposed GraphIt schedules.")
    ap.add_argument("--graphit-root", default=DEFAULT_GRAPHIT_ROOT,
                    help="your GraphIt checkout; sets the runtime-lib include "
                         "path and the default graph location")
    ap.add_argument("--runtime-lib", default=None,
                    help="override just the -I include path")
    ap.add_argument("--graph", default=None)
    ap.add_argument("--reps", type=int, default=10, help="repetitions per binary")
    ap.add_argument("--timeout", type=int, default=300, help="seconds per run")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-binaries", action="store_true")
    a = ap.parse_args()

    global RUNTIME_LIB
    groot = os.path.abspath(a.graphit_root)
    RUNTIME_LIB = os.path.abspath(a.runtime_lib) if a.runtime_lib \
        else os.path.join(groot, "src", "runtime_lib")
    graph = os.path.abspath(a.graph) if a.graph \
        else os.path.join(groot, "test", "graphs", "rmat10.el")
    preflight(graph)
    trials = load_trials()
    if not trials:
        die("no timeable trials found in " + PILOT)

    # Several samples often propose the SAME schedule, which compiles to
    # identical C++. Compile and time each distinct program once.
    groups = {}
    for t in trials:
        groups.setdefault(sha_of(t["cpp"]), []).append(t)

    info = machine_info()
    print("host   : {0}  ({1} logical CPUs)".format(info["hostname"], info["logical_cpus"]))
    print("cpu    : {0}".format(info["cpu_model"] or "unknown"))
    print("threads: OMP_NUM_THREADS={0}".format(info["omp_num_threads"]))
    print("graph  : {0}".format(graph))
    print("trials : {0} timeable, {1} distinct programs, {2} reps each\n".format(
        len(trials), len(groups), a.reps))

    workdir = os.path.join(RESULTS, "_bench_build")
    os.makedirs(workdir, exist_ok=True)
    rows = []
    for n, (sha, members) in enumerate(sorted(groups.items()), 1):
        rep = members[0]
        label = rep["label"] + ("" if len(members) == 1 else "  (x{0} identical)".format(len(members)))
        binary = os.path.join(workdir, "bench_" + sha)
        print("[{0}/{1}] {2}".format(n, len(groups), label))

        cmd, err = compile_one(rep["cpp"], binary, dry=a.dry_run)
        if a.dry_run:
            print("        would compile: {0}\n        would run {1}x: {2} {3}".format(cmd, a.reps, binary, graph))
            continue
        if cmd is None:
            print("        COMPILE FAILED\n{0}".format(err))
            rows.append({"cpp_sha256": sha, "label": rep["label"], "model": rep["model"],
                         "effort": rep["effort"], "status": rep["status"],
                         "n_identical": len(members), "schedule": rep["schedule"],
                         "error": "compile failed: " + err[-300:], "median_s": None})
            continue

        scores, rerr = time_one(binary, graph, a.reps, a.timeout)
        if rerr or not scores:
            print("        RUN FAILED: {0}".format(rerr))
            rows.append({"cpp_sha256": sha, "label": rep["label"], "model": rep["model"],
                         "effort": rep["effort"], "status": rep["status"],
                         "n_identical": len(members), "schedule": rep["schedule"],
                         "error": "run failed: " + str(rerr), "median_s": None})
            continue

        s = summarize(scores)
        print("        median {0:.4f} ms   min {1:.4f} ms   stdev {2:.4f} ms".format(
            s["median_s"] * 1e3, s["min_s"] * 1e3, s["stdev_s"] * 1e3))
        row = {"cpp_sha256": sha, "label": rep["label"], "model": rep["model"],
               "effort": rep["effort"], "status": rep["status"],
               "n_identical": len(members), "schedule": rep["schedule"],
               "run_ids": [m["run_id"] for m in members], "compile_cmd": cmd,
               "error": None, "all_scores_s": scores}
        row.update(s)
        rows.append(row)
        row["run_id"] = rep["run_id"]

    if a.dry_run:
        print("\ndry run, nothing executed")
        return

    for r in rows:
        r.setdefault("run_id", r["label"])

    # Speedup relative to the no-schedule baseline.
    base = next((r for r in rows if r["run_id"] == "graphit-default" and r.get("median_s")), None)
    for r in rows:
        r["speedup_vs_default"] = (round(base["median_s"] / r["median_s"], 3)
                                   if base and r.get("median_s") else None)

    host = info["hostname"] or "unknown"
    out_json = os.path.join(RESULTS, "bench_{0}.json".format(host))
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump({"machine": info, "graph": graph, "reps": a.reps,
                   "methodology": "min of 10 in-program trials per run; "
                                  "median across reps; matches graphit_autotuner",
                   "results": rows}, fh, indent=2)

    out_csv = os.path.join(RESULTS, "bench_{0}.csv".format(host))
    cols = ["run_id", "model", "effort", "status", "n_identical", "median_s",
            "min_s", "mean_s", "stdev_s", "speedup_vs_default", "error", "schedule"]
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x.get("median_s") is None, x.get("median_s") or 0)):
            w.writerow(r)

    print("\n" + "=" * 78)
    print("{0:<34} {1:>11} {2:>11} {3:>9}".format("schedule", "median ms", "min ms", "vs def"))
    print("-" * 78)
    for r in sorted(rows, key=lambda x: (x.get("median_s") is None, x.get("median_s") or 0)):
        if r.get("median_s") is None:
            print("{0:<34} {1:>11} {2:>11} {3:>9}".format(r["label"][:34], "FAILED", "-", "-"))
        else:
            print("{0:<34} {1:>11.4f} {2:>11.4f} {3:>9}".format(
                r["label"][:34], r["median_s"] * 1e3, r["min_s"] * 1e3,
                "{0:.2f}x".format(r["speedup_vs_default"]) if r["speedup_vs_default"] else "-"))
    print("=" * 78)

    png = os.path.join(RESULTS, "bench_{0}.png".format(host))
    made, detail = make_plot(rows, png, os.path.basename(graph))
    print("\nwrote {0}\nwrote {1}".format(out_json, out_csv))
    if made:
        print("wrote {0}".format(detail))
    else:
        print("no plot: {0} (the CSV above has everything)".format(detail))
        print("  to enable: pip3 install matplotlib, then rerun")

    if not a.keep_binaries:
        shutil.rmtree(workdir, ignore_errors=True)

    print("\nNOTE: rmat10 is 1024 vertices / 4 KB of vertex data against a 12 MB L3.")
    print("Differences here are likely within noise. Check stdev_s before")
    print("concluding one schedule beats another. See results/NOTES.md.")


if __name__ == "__main__":
    main()
