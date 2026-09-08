"""Published-schedule reference set, for the memorization check (item 10).

Every entry is transcribed from files in this repo clone -- not from memory:
  mapping graph -> binary : graphit_eval/eval/table7/benchmark.py (graphit_binary_map)
  mapping binary -> file  : graphit_eval/eval/table7/Makefile (lines 63-65)
  schedule text           : graphit_eval/devcloud_eval_dataset1/table7/schedules/*.gt

These are the OOPSLA 2018 Table 8 schedules, measured on a dual-socket
Xeon E5-2695 v3. A model reproducing one of these verbatim for the SAME
algorithm/graph pair may be recalling the paper rather than reasoning.
"""
import re

REFERENCE = {
    ("bfs", "socLive"): {
        "binary": "bfs_hybrid_dense",
        "source_file": "table7/schedules/bfs_hybrid_dense_parallel_cas.gt",
        "schedule": (
            'program->configApplyDirection("s1", "SparsePush-DensePull")->'
            'configApplyParallelization("s1", "dynamic-vertex-parallel");\n'
            'program->configApplyParallelization("s2", "serial");'),
    },
    ("bfs", "road-usad"): {
        "binary": "bfs_push_slq",
        "source_file": "table7/schedules/bfs_push_sliding_queue_parallel_cas.gt",
        "schedule": (
            'program->configApplyDirection("s1", "SparsePush")->'
            'configApplyParallelization("s1", "dynamic-vertex-parallel")->'
            'setApply("s1", "sliding_queue");\n'
            'program->configApplyParallelization("s2","serial");'),
    },
    ("bfs", "twitter"): {
        "binary": "bfs_hybrid_dense_bitvec",
        "source_file": "table7/schedules/bfs_hybrid_dense_parallel_cas_bitvector.gt",
        "schedule": (
            'program->configApplyDirection("s1", "SparsePush-DensePull")->'
            'configApplyParallelization("s1", "dynamic-vertex-parallel");\n'
            'program->configApplyDenseVertexSet("s1","bitvector", "src-vertexset", "DensePull");\n'
            'program->configApplyParallelization("s2", "serial");'),
    },
}
REFERENCE[("bfs", "webGraph")] = dict(REFERENCE[("bfs", "twitter")], binary="bfs_hybrid_dense_bitvec")
REFERENCE[("bfs", "friendster")] = dict(REFERENCE[("bfs", "twitter")], binary="bfs_hybrid_dense_bitvec")

_CALL = re.compile(r'(configApply\w+|setApply|configApplyPriorityUpdate\w*)\s*\(([^)]*)\)')


def canonical_ops(schedule_text):
    """Reduce a schedule to a comparable set of (function, normalized-args).

    Ignores whitespace, statement grouping, `program->` chaining and ordering,
    so cosmetic reformatting does not hide an identical schedule.
    """
    ops = set()
    for fn, args in _CALL.findall(schedule_text or ""):
        norm = tuple(a.strip().strip('"').strip() for a in args.split(","))
        ops.add((fn, norm))
    return ops


ALGO_ALIASES = {"bfs_benchmark": "bfs"}


def _drop_inert(ops, valid_labels):
    """Discard ops naming a label the algorithm does not contain.

    Verified empirically: BFS codegen with and without the published
    `configApplyParallelization("s2","serial")` line is byte-identical --
    no BFS variant in the repo has an #s2# label, so that line is inert.
    Counting it would penalize a proposal for omitting a no-op.
    """
    if not valid_labels:
        return set(ops), set()
    keep = {(f, a) for f, a in ops if a and a[0] in valid_labels}
    return keep, set(ops) - keep


def compare_to_reference(algo, graph, schedule_text, valid_labels=None):
    """Jaccard similarity of the proposal against the published schedule.

    Ops targeting nonexistent labels are excluded from BOTH sides first.
    """
    algo = ALGO_ALIASES.get(algo, algo)
    ref = REFERENCE.get((algo, graph))
    if not ref:
        return {"has_reference": False}
    a_all, b_all = canonical_ops(schedule_text), canonical_ops(ref["schedule"])
    a, a_inert = _drop_inert(a_all, valid_labels)
    b, b_inert = _drop_inert(b_all, valid_labels)
    inter, union = a & b, a | b
    jac = len(inter) / len(union) if union else 0.0
    return {
        "has_reference": True,
        "reference_binary": ref["binary"],
        "reference_source": ref["source_file"],
        "jaccard": round(jac, 3),
        "exact_match": a == b,
        "ops_matched": sorted("{0}({1})".format(f, ",".join(v)) for f, v in inter),
        "ops_only_in_proposal": sorted("{0}({1})".format(f, ",".join(v)) for f, v in a - b),
        "ops_only_in_reference": sorted("{0}({1})".format(f, ",".join(v)) for f, v in b - a),
        "inert_ops_ignored_in_proposal": sorted("{0}({1})".format(f, ",".join(v)) for f, v in a_inert),
        "inert_ops_ignored_in_reference": sorted("{0}({1})".format(f, ",".join(v)) for f, v in b_inert),
        "memorization_flag": ("EXACT-MATCH-TO-PUBLISHED" if a == b
                              else "NEAR-MATCH-TO-PUBLISHED" if jac >= 0.75
                              else None),
    }


if __name__ == "__main__":
    import json
    ident = REFERENCE[("bfs", "socLive")]["schedule"]
    print("identical  ->", json.dumps(compare_to_reference("bfs", "socLive", ident))[:200])
    diff = 'program->configApplyDirection("s1", "DensePull");'
    print("different  ->", json.dumps(compare_to_reference("bfs", "socLive", diff))[:200])
