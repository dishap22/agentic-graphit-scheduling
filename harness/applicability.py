"""Decide which schedule knobs can help, given a machine, a graph and an
algorithm. Nothing here is hardcoded to rmat10 or to one laptop: every verdict
is computed from machine.json, graphs.json and the algorithm source, so
re-pointing machine.json at a different host re-derives all of them.

Two distinct verdicts, which must not be conflated when scoring a pilot:

  TOOLCHAIN_DEFECT  the combination makes GraphIt fail (or crash) for reasons
                    that are a compiler limitation, not a bad schedule choice.
  INAPPLICABLE      the combination compiles, but cannot help on this
                    machine/graph. Proposing it is a judgement error by the
                    model, and a legitimate thing to measure.

Usage:
    python harness/applicability.py                 # report for the current config
    python harness/applicability.py --graph socLive
"""
import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))

# GraphIt compound-assignment reduction operators.
REDUCTION_OPS = ("min=", "max=", "+=", "*=", "&=", "|=")

# Bytes per vertex for the element types a vector{Vertex}(T) can hold.
TYPE_BYTES = {"int": 4, "uint": 4, "float": 4, "double": 8, "bool": 1}


def algorithm_properties(algo_path):
    """Extract the structural facts that gate knob applicability."""
    with open(algo_path, encoding="utf-8", errors="replace") as fh:
        src = fh.read()

    labels = set(re.findall(r"#(s\d+)#", src))

    # The update function named by the labelled applyModified / apply call.
    upd = None
    for line in src.splitlines():
        if "#s" in line:
            m = re.search(r"apply(?:Modified|UpdatePriority)?\s*\(\s*(\w+)", line)
            if m:
                upd = m.group(1)
                break

    # Does that function reduce, or plainly assign?
    reduction = None
    if upd:
        m = re.search(r"func\s+" + re.escape(upd) + r"\s*\(.*?\)(.*?)\bend\b", src, re.S)
        body = m.group(1) if m else ""
        for op in REDUCTION_OPS:
            if op in body:
                reduction = op
                break

    # Width of the per-vertex tracking data, for cache-fit arithmetic.
    vec_bytes = {}
    for name, typ in re.findall(r"const\s+(\w+)\s*:\s*vector\{Vertex\}\((\w+)\)", src):
        vec_bytes[name] = TYPE_BYTES.get(typ, 4)

    return {
        "algo_file": algo_path,
        "labels": sorted(labels),
        "update_function": upd,
        "reduction_op": reduction,
        "update_is_reduction": reduction is not None,
        "vertex_vectors": vec_bytes,
        "bytes_per_vertex": sum(vec_bytes.values()) or 4,
    }


def _int(v, default=0):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def evaluate(machine, graph, algo):
    """Return {knob: verdict} for this (machine, graph, algorithm) triple."""
    numa_nodes = _int(machine.get("numa_nodes"), 1)
    threads = _int(machine.get("hardware_threads_total"), 1)
    llc_mb = _int(machine.get("l3_cache_per_socket_mb"), 0)
    llc = llc_mb * 1024 * 1024
    nv = _int(graph.get("num_vertices"), 0)
    working_set = nv * algo["bytes_per_vertex"]

    v = {}

    # ---- NUMA ----------------------------------------------------------
    # Verified empirically: configApplyNUMA on an apply whose update is a plain
    # assignment crashes graphitc (access violation). Segmented NUMA computes
    # partial results per segment and merges them; an assignment is
    # last-writer-wins and has no merge, so there is nothing to combine with.
    if not algo["update_is_reduction"]:
        v["numa"] = {
            "verdict": "TOOLCHAIN_DEFECT",
            "reason": "update function {0} uses plain assignment, not a reduction; "
                      "GraphIt crashes rather than erroring".format(algo["update_function"]),
        }
    elif numa_nodes <= 1:
        v["numa"] = {"verdict": "INAPPLICABLE",
                     "reason": "machine has {0} NUMA node".format(numa_nodes)}
    else:
        v["numa"] = {"verdict": "APPLICABLE",
                     "reason": "{0} NUMA nodes and a reducing update ({1})".format(
                         numa_nodes, algo["reduction_op"]),
                     "requires": "direction DensePull plus a configApplyNumSSG on the same label"}

    # ---- cache segmentation --------------------------------------------
    if llc <= 0 or nv <= 0:
        v["cache_segmentation"] = {"verdict": "UNKNOWN",
                                   "reason": "need l3_cache_per_socket_mb and num_vertices"}
    elif working_set <= llc:
        v["cache_segmentation"] = {
            "verdict": "INAPPLICABLE",
            "reason": "per-vertex working set {0:.1f} KB fits in {1} MB LLC".format(
                working_set / 1024.0, llc_mb),
            "working_set_bytes": working_set,
        }
    else:
        v["cache_segmentation"] = {
            "verdict": "APPLICABLE",
            "reason": "working set {0:.1f} MB exceeds {1} MB LLC".format(
                working_set / 1048576.0, llc_mb),
            "working_set_bytes": working_set,
            "suggested_min_segments": -(-working_set // llc),
        }

    # ---- parallelization -------------------------------------------------
    v["parallelization"] = ({"verdict": "APPLICABLE",
                             "reason": "{0} hardware threads".format(threads)}
                            if threads > 1 else
                            {"verdict": "INAPPLICABLE",
                             "reason": "single hardware thread"})

    # Direction and frontier representation depend on frontier density over the
    # traversal, which this cannot determine statically. Deliberately not judged.
    for k in ("direction", "frontier_representation"):
        v[k] = {"verdict": "APPLICABLE",
                "reason": "depends on runtime frontier density; not judged statically"}

    return v


def load(graph_key, machine_path=None, algo_name="bfs_benchmark"):
    from config import algo_path
    machine = json.load(open(machine_path or os.path.join(HERE, "machine.json"), encoding="utf-8"))
    graphs = json.load(open(os.path.join(HERE, "graphs.json"), encoding="utf-8"))
    if graph_key not in graphs:
        raise SystemExit("unknown graph '{0}'; have {1}".format(graph_key, sorted(graphs)))
    algo = algorithm_properties(algo_path(algo_name))
    return machine, graphs[graph_key], algo, evaluate(machine, graphs[graph_key], algo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="rmat10")
    ap.add_argument("--algo", default="bfs_benchmark")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    machine, graph, algo, verdicts = load(a.graph, algo_name=a.algo)
    if a.json:
        print(json.dumps({"algorithm": algo, "verdicts": verdicts}, indent=2))
        return

    print("algorithm : {0}".format(os.path.basename(algo["algo_file"])))
    print("  update  : {0}() -> {1}".format(
        algo["update_function"],
        "reduction " + algo["reduction_op"] if algo["update_is_reduction"] else "plain assignment"))
    print("  labels  : {0}".format(", ".join(algo["labels"])))
    print("machine   : {0} NUMA node(s), {1} threads, {2} MB LLC".format(
        machine.get("numa_nodes"), machine.get("hardware_threads_total"),
        machine.get("l3_cache_per_socket_mb")))
    print("graph     : {0}, |V|={1:,}".format(a.graph, graph.get("num_vertices", 0)))
    print()
    for knob in sorted(verdicts):
        d = verdicts[knob]
        print("  {0:<24} {1:<17} {2}".format(knob, d["verdict"], d["reason"]))


if __name__ == "__main__":
    main()
