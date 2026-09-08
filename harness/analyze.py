"""Turn a completed pilot into the summary table.

Reads results/pilot.jsonl (raw facts: what the compiler did) and interprets it
against machine.json + graphs.json via applicability.py. Interpretation lives
here rather than in the pilot so that results can be re-scored later, or scored
for a different machine, without re-running any model calls.

The central distinction this makes, which a raw status count cannot:

  INVALID           the model wrote a schedule GraphIt refuses. A real error.
  JUDGEMENT ERROR   the schedule is valid, but uses a knob that cannot help on
                    this machine/graph (e.g. NUMA on a single-node host). This
                    is the interesting failure, and it is NOT a validity problem.
  TOOLCHAIN DEFECT  the schedule failed for a known GraphIt bug rather than a
                    bad choice. Excluded from validity, reported separately.

If a bench_<host>.json from harness/bench.py is present, runtimes are merged in.

    python harness/analyze.py
    python harness/analyze.py --graph rmat10 --out results/summary.md
"""
import argparse
import collections
import glob
import json
import io
import os
import re

from applicability import load as load_applicability
from config import RESULTS
from reference import compare_to_reference

PILOT = os.path.join(RESULTS, "pilot.jsonl")

# Which knob each scheduling call belongs to.
CALL_KNOB = [
    (r"configApplyDirection", "direction"),
    (r"configApplyParallelization|configParForGrainSize", "parallelization"),
    (r"configApplyDenseVertexSet|configApplyDataStructure", "frontier_representation"),
    (r"configApplyNumSSG|configApplyNumSegments", "cache_segmentation"),
    (r"configApplyNUMA|configApplyNumaAware", "numa"),
    (r"fuseFields|fuseForLoop|fuseApplyFunctions|splitForLoop", "fusion"),
]
VALID = ("OK", "NO_OP_EQUALS_DEFAULT")


def knobs_used(schedule_text):
    """Knob categories touched by a schedule, including via bare setApply."""
    s = schedule_text or ""
    found = set()
    for pat, knob in CALL_KNOB:
        if re.search(pat, s):
            found.add(knob)
    if re.search(r'setApply\s*\(\s*"[^"]+"\s*,\s*"numa_aware"', s):
        found.add("numa")
    if re.search(r'setApply\s*\(\s*"[^"]+"\s*,\s*"(pull|push|hybrid_dense\w*)"', s):
        found.add("direction")
    if re.search(r'setApply\s*\(\s*"[^"]+"\s*,\s*"(serial|parallel)"', s):
        found.add("parallelization")
    if re.search(r'setApply\s*\(\s*"[^"]+"\s*,\s*"pull_frontier_bitvector"', s):
        found.add("frontier_representation")
    if re.search(r'setApply\s*\(\s*"[^"]+"\s*,\s*"num_segment"', s):
        found.add("cache_segmentation")
    return found


def load_rows(path):
    rows, seen = [], set()
    if not os.path.exists(path):
        raise SystemExit("no pilot log at {0}; run harness/run_pilot.py first".format(path))
    with io.open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            rid = r.get("run_id")
            if rid in seen:          # a re-run appended to the same log
                rows = [x for x in rows if x.get("run_id") != rid]
            seen.add(rid)
            rows.append(r)
    return rows


def load_runtimes():
    """run_id -> median seconds, from any bench_<host>.json present."""
    out, hosts = {}, []
    for p in sorted(glob.glob(os.path.join(RESULTS, "bench_*.json"))):
        try:
            d = json.load(io.open(p, encoding="utf-8"))
        except ValueError:
            continue
        hosts.append((d.get("machine", {}).get("hostname", "?"), os.path.basename(p)))
        for r in d.get("results", []):
            if r.get("median_s") is None:
                continue
            for rid in r.get("run_ids", []) or [r.get("run_id")]:
                if rid:
                    out[rid] = r["median_s"]
    return out, hosts


def classify(row, verdicts):
    """Return (bucket, detail). Buckets: valid, invalid, toolchain, harness."""
    st = row.get("status")
    if st in ("PARSE_FAIL",):
        return "harness", "no schedule could be extracted"
    if st in ("API_ERROR", "VALIDATOR_ERROR", "HARNESS_ERROR", "TIMEOUT"):
        return "harness", st
    used = knobs_used(row.get("schedule_text"))
    defective = [k for k in used if verdicts.get(k, {}).get("verdict") == "TOOLCHAIN_DEFECT"]
    if st in VALID:
        return "valid", ""
    if defective:
        return "toolchain", "uses {0}: {1}".format(
            ", ".join(sorted(defective)), verdicts[defective[0]]["reason"])
    return "invalid", st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default=None, help="default: whatever the log used")
    ap.add_argument("--algo", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "summary.md"))
    a = ap.parse_args()

    rows = load_rows(PILOT)
    graph = a.graph or (rows[0].get("graph") if rows else "rmat10")
    algo = a.algo or (rows[0].get("algo") if rows else "bfs_benchmark")
    machine, graph_meta, algo_props, verdicts = load_applicability(graph, algo_name=algo)
    runtimes, hosts = load_runtimes()

    L = []
    def w(s=""):
        L.append(s)
        print(s)

    w("# Pilot summary: {0} on {1}".format(algo, graph))
    w()
    w("{0} trials. Machine: {1} NUMA node(s), {2} threads, {3} MB LLC. "
      "Graph |V|={4:,}.".format(len(rows), machine.get("numa_nodes"),
                                machine.get("hardware_threads_total"),
                                machine.get("l3_cache_per_socket_mb"),
                                graph_meta.get("num_vertices", 0)))
    prompts = sorted({r.get("prompt_sha256") for r in rows if r.get("prompt_sha256")})
    w("Prompt sha: {0}".format(", ".join(prompts) or "n/a"))
    if len(prompts) > 1:
        w("WARNING: rows span more than one prompt version; they are not comparable.")
    w()

    # ---- buckets -------------------------------------------------------
    buckets = collections.OrderedDict((k, []) for k in ("valid", "invalid", "toolchain", "harness"))
    for r in rows:
        b, detail = classify(r, verdicts)
        buckets[b].append((r, detail))

    w("## Outcomes")
    w()
    w("| bucket | n | share |")
    w("|---|---|---|")
    for k, v in buckets.items():
        w("| {0} | {1} | {2:.0f}% |".format(k, len(v), 100.0 * len(v) / max(1, len(rows))))
    w()
    scored = len(buckets["valid"]) + len(buckets["invalid"])
    if scored:
        w("Validity rate, excluding toolchain defects and harness errors: "
          "**{0}/{1} = {2:.0f}%**".format(len(buckets["valid"]), scored,
                                          100.0 * len(buckets["valid"]) / scored))
    w()

    # ---- per model x effort --------------------------------------------
    w("## By model and reasoning effort")
    w()
    w("| model | effort | valid | invalid | toolchain | harness |")
    w("|---|---|---|---|---|---|")
    keys = sorted({(r.get("model"), r.get("reasoning_effort")) for r in rows})
    for model, effort in keys:
        c = collections.Counter()
        for b, items in buckets.items():
            for r, _ in items:
                if (r.get("model"), r.get("reasoning_effort")) == (model, effort):
                    c[b] += 1
        w("| {0} | {1} | {2} | {3} | {4} | {5} |".format(
            model, effort, c["valid"], c["invalid"], c["toolchain"], c["harness"]))
    w()

    # ---- knob usage vs applicability ------------------------------------
    w("## Knob usage against what can help here")
    w()
    w("| knob | verdict | proposals | why |")
    w("|---|---|---|---|")
    for knob in sorted(verdicts):
        n = sum(1 for r in rows if knob in knobs_used(r.get("schedule_text")))
        w("| {0} | {1} | {2} | {3} |".format(knob, verdicts[knob]["verdict"], n,
                                             verdicts[knob]["reason"]))
    w()

    judgement = []
    for r in rows:
        bad = [k for k in knobs_used(r.get("schedule_text"))
               if verdicts.get(k, {}).get("verdict") == "INAPPLICABLE"]
        if bad and classify(r, verdicts)[0] == "valid":
            judgement.append((r["run_id"], sorted(bad)))
    w("**Judgement errors** (valid schedule, knob that cannot help here): "
      "{0}/{1}".format(len(judgement), len(rows)))
    for rid, bad in judgement:
        w("  - {0}: {1}".format(rid, ", ".join(bad)))
    w()
    if buckets["toolchain"]:
        w("**Toolchain defects** (excluded from validity):")
        for r, detail in buckets["toolchain"]:
            w("  - {0}: {1}".format(r["run_id"], detail))
        w()

    # ---- distinct schedules ---------------------------------------------
    w("## Distinct schedules proposed")
    w()
    groups = collections.OrderedDict()
    for r in rows:
        s = " ".join((r.get("schedule_text") or "(none)").split())
        groups.setdefault(s, []).append(r)
    hdr = "| n | models | status | schedule |"
    sep = "|---|---|---|---|"
    if runtimes:
        hdr = "| n | models | status | median ms | schedule |"
        sep = "|---|---|---|---|---|"
    w(hdr); w(sep)
    for s, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        models = ",".join(sorted({x.get("model", "?").split("-")[0] for x in rs}))
        st = rs[0].get("status")
        rt = [runtimes[x["run_id"]] for x in rs if x["run_id"] in runtimes]
        cells = [str(len(rs)), models, st]
        if runtimes:
            cells.append("{0:.4f}".format(1000 * min(rt)) if rt else "-")
        cells.append("`" + (s.replace("schedule:", "").strip()[:150] or "-") + "`")
        w("| " + " | ".join(cells) + " |")
    w()
    if hosts:
        w("Runtimes merged from: {0}".format(", ".join("{0} ({1})".format(h, f) for h, f in hosts)))
    else:
        w("_No bench_<host>.json present, so no runtime column. "
          "Run harness/bench.py on a Linux host with a GraphIt build._")
    w()

    # ---- memorization ----------------------------------------------------
    flagged = []
    for r in rows:
        if not r.get("schedule_text"):
            continue
        m = r.get("memorization") or compare_to_reference(algo, graph, r["schedule_text"], {"s1"})
        if m.get("memorization_flag"):
            flagged.append((r["run_id"], m["memorization_flag"], m.get("jaccard")))
    w("## Memorization check")
    w()
    if not (rows and (rows[0].get("memorization") or {}).get("has_reference", False)):
        w("No published schedule exists for {0}/{1}, so this check is inert for "
          "this pass. It fires when socLive or road-usad are added.".format(algo, graph))
    elif flagged:
        for rid, flag, jac in flagged:
            w("  - {0}: {1} (jaccard {2})".format(rid, flag, jac))
    else:
        w("No proposal matched a published schedule.")
    w()

    with io.open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\nwrote {0}".format(a.out))


if __name__ == "__main__":
    main()
