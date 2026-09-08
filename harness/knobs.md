# GraphIt scheduling API — accepted values

Every value below was read out of the compiler source in this clone, not from
documentation or memory. The doc comments in
`include/graphit/frontend/high_level_schedule.h` are STALE — they list
`SparsePushDensePull` (no hyphen) and `SparsePull`, neither of which the
compiler accepts. Source of truth is `src/frontend/high_level_schedule.cpp`.

A schedule file has the form:

```
schedule:
    program->configApplyDirection("s1", "SparsePush-DensePull")->configApplyParallelization("s1", "dynamic-vertex-parallel");
    program->configApplyDenseVertexSet("s1", "bitvector", "src-vertexset", "DensePull");
```

Calls may be chained with `->` or written as separate `program->...;` statements.
`"s1"` is the label on the apply operator in the algorithm (`#s1#` in the .gt file).

## 1. Traversal direction — `configApplyDirection(label, direction)`
Accepted (high_level_schedule.cpp:504-576):
`"SparsePush"`, `"DensePull"`, `"DensePush"`,
`"SparsePush-DensePull"`, `"DensePull-SparsePush"`,
`"DensePush-SparsePush"`, `"SparsePush-DensePush"`
Anything else: `unsupported direction` -> throw.
NOT accepted: `"SparsePull"`, `"SparsePushDensePull"`.
Direction should be the FIRST scheduling command — it overrides the iteration space.

## 2. Parallelization — `configApplyParallelization(label, strategy, grain_size=1024, direction="all")`
Accepted: `"serial"`, `"static-vertex-parallel"`, `"dynamic-vertex-parallel"`,
`"edge-aware-dynamic-vertex-parallel"`.
Anything else: `unsupported parallelization strategy` -> throw.

## 3. Frontier / dense vertexset representation — `configApplyDenseVertexSet(label, config, vertexset="src-vertexset", direction="all")`
`config`: `"bitvector"` (enables it) or `"boolean-array"` (the default; accepted
but a no-op). `vertexset` must be `"src-vertexset"`; `"dst-vertexset"` throws.
CONSTRAINT: throws on a Push iteration space. On a hybrid direction you MUST
pass `direction="DensePull"` explicitly, or the Push half throws.

## 4. Cache segmentation — `configApplyNumSSG(label, config, num_segment, direction="all")`
`config`: only `"fixed-vertex-count"` works. `"edge-aware-vertex-count"` is
present in the source but throws unconditionally.
CONSTRAINT: requires the direction to be `"DensePull"` — otherwise
`unsupported direction for partition SSGs` -> throw.
`num_segment` is an int (or the string `"argv[N]"` to read it at runtime).
It should be chosen so a segment's vertex data fits in last-level cache.

## 5. NUMA placement — `configApplyNUMA(label, config, direction="all")`
`config`: `"serial"`, `"static-parallel"`, `"dynamic-parallel"`.
CONSTRAINT: requires direction `"DensePull"`, same as NumSSG.
Requires an OpenMP build; it is a no-op on a single NUMA node.

## 6. Fusion — kernel/loop/field fusion (program-level, not per-label)
`fuseFields(field1, field2)` or `fuseFields([...])` — array-of-structs layout.
`fuseForLoop(loop1, loop2, fused_label)`
`fuseApplyFunctions(apply1, apply2, fused_name)`
`splitForLoop(orig, l1, l2, range1, range2)`
The autotuner cannot search these; they are user-supplied.

## Also available (beyond the six)
`setApply(label, "sliding_queue")` — used by the published road-network BFS
schedule. Other `setApply` strings: `pull_edge_based_load_balance` (with an int
grain size), `pull`, `hybrid_dense`, `num_segment`, `delta`,
`bucket_merge_threshold`, `num_open_buckets`, `grain_size`.
`configApplyDeduplication(label, "enable"|"disable")`
`configParForGrainSize(label, grain_size)`
`configIntersection(label, ...)` — for triangle counting.
`configApplyPriorityUpdate` / `configApplyPriorityUpdateDelta` — ordered
algorithms (SSSP delta-stepping) only; not applicable to BFS.
