"""Compute graph statistics for the prompt's graph-description block.

Reads GAPBS-style edge lists (.el / .wel: one "src dst [weight]" per line).
Emits JSON. Every number here is measured from the file -- nothing inferred.

Usage:
    python graph_stats.py ../graphit/test/graphs/rmat10.el [--undirected]
"""
import argparse, json, os, sys
from collections import Counter


def summarize(path, undirected=False):
    out_deg, in_deg = Counter(), Counter()
    verts = set()
    n_edges = 0
    n_selfloop = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] in "#%":
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                s, d = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            verts.add(s); verts.add(d)
            out_deg[s] += 1; in_deg[d] += 1
            if undirected:
                out_deg[d] += 1; in_deg[s] += 1
            if s == d:
                n_selfloop += 1
            n_edges += 1

    nv = (max(verts) + 1) if verts else 0
    degs = sorted(out_deg.get(v, 0) for v in range(nv))

    def pct(p):
        if not degs:
            return 0
        return degs[min(len(degs) - 1, int(round(p / 100.0 * (len(degs) - 1))))]

    isolated = sum(1 for v in range(nv) if out_deg.get(v, 0) == 0 and in_deg.get(v, 0) == 0)
    top = out_deg.most_common(5)
    total_out = sum(degs)

    return {
        "source_file": os.path.basename(path),
        "provenance": "measured from file",
        "treated_as": "undirected (each line counted both ways)" if undirected
                      else "directed (each line counted once)",
        "num_vertices_max_id_plus_1": nv,
        "num_vertices_appearing": len(verts),
        "num_edges_lines": n_edges,
        "num_self_loops": n_selfloop,
        "num_isolated_vertices": isolated,
        "avg_out_degree": round(total_out / nv, 3) if nv else 0,
        "median_out_degree": pct(50),
        "p90_out_degree": pct(90),
        "p99_out_degree": pct(99),
        "max_out_degree": degs[-1] if degs else 0,
        "max_in_degree": max(in_deg.values()) if in_deg else 0,
        "top5_out_degree_vertices": [{"vertex": v, "out_degree": d} for v, d in top],
        "skew_note": ("max/avg out-degree ratio = {0}".format(
            round(degs[-1] / (total_out / nv), 1)) if nv and total_out else "n/a"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("graph")
    ap.add_argument("--undirected", action="store_true")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    if not os.path.exists(a.graph):
        sys.exit("no such graph file: " + a.graph)
    s = summarize(a.graph, a.undirected)
    txt = json.dumps(s, indent=2)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
