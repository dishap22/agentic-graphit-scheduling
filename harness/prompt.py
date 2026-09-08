"""Assemble the schedule-generation prompt.

Refuses to build if machine.json still contains FILL_ME, so the pilot cannot
accidentally run against invented hardware.

NOTE ON EXAMPLE CHOICE: the worked examples are PageRank, CC and CF -- never
BFS. Including a BFS example would hand the model the answer and make the
memorization check (reference.py) meaningless. The CC example does use
"SparsePush-DensePull", which is also the published BFS/socLive direction, so
direction choice may be primed; this is recorded in results/NOTES.md.
"""
import json, os

from config import algo_path, algo_labels

HERE = os.path.dirname(os.path.abspath(__file__))
APPS = os.path.abspath(os.path.join(HERE, "..", "graphit", "apps"))
SCHEDDIR = os.path.abspath(os.path.join(HERE, "..", "graphit", "test", "input_with_schedules"))

EXAMPLES = [
    ("PageRank, pull with cache segmentation", "pagerank_pull_parallel_segment.gt"),
    ("Connected Components, hybrid + bitvector + NUMA", "cc_hybrid_dense_parallel_bitvector_numa.gt"),
    ("Collaborative Filtering, pull with edge-based load balance", "cf_pull_parallel_load_balance_segment.gt"),
]


def _load(p):
    with open(p, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _check_filled(d, name):
    bad = [k for k, v in d.items()
           if isinstance(v, str) and "FILL_ME" in v and not k.startswith("_")]
    if bad:
        raise SystemExit(
            "{0} still has unfilled fields: {1}\n"
            "Fill them in before running the pilot -- do not guess hardware specs."
            .format(name, ", ".join(bad)))


def machine_block(path=None):
    m = json.load(open(path or os.path.join(HERE, "machine.json"), encoding="utf-8"))
    _check_filled(m, "machine.json")
    return (
        "Machine: {label}\n"
        "  CPU                  : {cpu_model}\n"
        "  Sockets              : {sockets}\n"
        "  Physical cores       : {physical_cores_total}\n"
        "  Hardware threads     : {hardware_threads_total}\n"
        "  L3 cache per socket  : {l3_cache_per_socket_mb} MB\n"
        "  NUMA nodes           : {numa_nodes}  (numactl available: {numactl_available})\n"
        "  RAM                  : {ram_gb} GB {memory_type}\n"
        "  Parallel runtime     : {parallel_runtime}\n"
        "  Transparent hugepages: {transparent_hugepages}\n"
    ).format(**m)


def graph_block(graph_key):
    g = json.load(open(os.path.join(HERE, "graphs.json"), encoding="utf-8"))[graph_key]
    return (
        "Input graph: {display_name}\n"
        "  Type           : {type}\n"
        "  |V|            : {num_vertices:,}\n"
        "  |E|            : {num_edges:,}\n"
        "  Degree profile : {degree_character}\n"
    ).format(**g)


def build_prompt(algo="bfs_benchmark", graph_key="rmat10", machine_path=None):
    algo_src = _load(algo_path(algo))
    labels = sorted(algo_labels(algo))
    knobs = _load(os.path.join(HERE, "knobs.md"))
    ex = []
    for title, fname in EXAMPLES:
        body = _load(os.path.join(SCHEDDIR, fname)).strip()
        ex.append("### {0}\n(from test/input_with_schedules/{1})\n```\n{2}\n```".format(title, fname, body))

    return """You are choosing a GraphIt schedule for a graph algorithm.

GraphIt separates the algorithm from the schedule. The algorithm below is
fixed. Your job is to write the SCHEDULE that will make it run fastest on the
specific machine and input graph described below.

## The algorithm ({algo}.gt)

```
{algo_src}
```

The only scheduling label in this algorithm is `{labels}` (written `#s1#` in
the source above). Every scheduling command must target that label. GraphIt
silently IGNORES a command naming a label that does not exist -- it will not
error, it will just produce the default schedule -- so do not invent labels.

## The scheduling language

{knobs}

## Worked examples of real GraphIt schedules

These are real schedules from the GraphIt test suite, shown so you have exact
syntax. They are for OTHER algorithms -- do not assume any of them is right here.

{examples}

## Target machine

```
{machine}
```

## Target input graph

```
{graph}
```

## Your task

Propose the single schedule you expect to be fastest for this algorithm on
this machine and this graph.

Think about how the graph's structure and the machine's cache and core count
interact with each knob: frontier density over the course of the traversal,
whether a pull direction ever pays for itself, whether the vertex data of one
segment fits in last-level cache, and whether NUMA placement can apply at all.

Respond with the schedule in a single fenced code block, starting with the
line `schedule:`. Put any reasoning BEFORE the code block. Output exactly one
code block.
""".format(algo=algo, labels="`, `".join(labels), algo_src=algo_src.strip(), knobs=knobs.strip(),
           examples="\n\n".join(ex), machine=machine_block(machine_path).strip(),
           graph=graph_block(graph_key).strip())


if __name__ == "__main__":
    import sys
    try:
        p = build_prompt("bfs_benchmark", sys.argv[1] if len(sys.argv) > 1 else "rmat10")
    except SystemExit as e:
        print(e); raise
    print(p)
