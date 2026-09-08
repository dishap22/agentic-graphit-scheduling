# GraphIt scheduling API

A schedule file looks like this:

```
schedule:
    program->configApplyDirection("s1", "SparsePush-DensePull")->configApplyParallelization("s1", "dynamic-vertex-parallel");
    program->configApplyDenseVertexSet("s1", "bitvector", "src-vertexset", "DensePull");
```

Calls chain with `->` or stand alone as `program->...;` statements. The first
argument is the label on the apply operator being scheduled (`#s1#` in the
algorithm source).

Direction sets the iteration space that the other commands are applied to, so
it must come before any other command on the same label.

## 1. Traversal direction

`configApplyDirection(label, direction)`

`direction`: `"SparsePush"`, `"DensePull"`, `"SparsePush-DensePull"`,
`"DensePull-SparsePush"`, `"DensePush-SparsePush"`, `"SparsePush-DensePush"`

## 2. Parallelization

`configApplyParallelization(label, strategy, grain_size=1024, direction="all")`

`strategy`: `"serial"`, `"static-vertex-parallel"`, `"dynamic-vertex-parallel"`,
`"edge-aware-dynamic-vertex-parallel"`

`grain_size` is an int. `direction` restricts the command to one half of a
hybrid direction; `"all"` applies it to both.

## 3. Frontier representation

`configApplyDenseVertexSet(label, config, vertexset="src-vertexset", direction="all")`

`config`: `"bitvector"`, `"boolean-array"`
`vertexset`: `"src-vertexset"`

Applies to a pull iteration space. On a hybrid direction, scope it with
`direction="DensePull"`.

## 4. Cache segmentation

`configApplyNumSSG(label, config, num_segment, direction="all")`

`config`: `"fixed-vertex-count"`
`num_segment`: an int, or the string `"argv[N]"` to take it from the command
line at run time.

Requires `direction="DensePull"`. Segments partition the vertex data so that
one segment's working set can fit in cache.

## 5. NUMA

`configApplyNUMA(label, config, direction="all")`

`config`: `"serial"`, `"static-parallel"`, `"dynamic-parallel"`

Requires `direction="DensePull"`.

## 6. Fusion

`fuseFields(field1, field2)` or `fuseFields([field, ...])` lays out multiple
vertex data fields as an array of structs.
`fuseForLoop(loop1, loop2, fused_label)` fuses two labelled loops.
`fuseApplyFunctions(apply1, apply2, fused_name)` fuses two labelled apply
operators.
`splitForLoop(loop, label1, label2, range1, range2)` splits one loop in two.

## Other operator settings

`setApply(label, value)`, where `value` is one of:
`"push"`, `"pull"`, `"hybrid_dense"`, `"hybrid_dense_forward"`, `"serial"`,
`"parallel"`, `"enable_deduplication"`, `"disable_deduplication"`,
`"sliding_queue"`, `"pull_frontier_bitvector"`,
`"pull_edge_based_load_balance"`, `"numa_aware"`, `"lazy_priority_update"`,
`"eager_priority_update"`, `"eager_priority_update_with_merge"`,
`"constant_sum_reduce_before_update"`

`setApply(label, value, int_param)`, where `value` is one of:
`"pull_edge_based_load_balance"`, `"pull"`, `"hybrid_dense"`, `"num_segment"`,
`"delta"`, `"bucket_merge_threshold"`, `"num_open_buckets"`, `"grain_size"`

`configApplyDeduplication(label, config)` with `config` one of
`"enable_deduplication"`, `"disable_deduplication"`

`configParForGrainSize(label, int)`

`configIntersection(label, method)` with `method` one of
`"NaiveIntersection"`, `"MultiskipIntersection"`, `"HiroshiIntersection"`,
`"BinarySearchIntersection"`, `"CombinedIntersection"`

`configApplyPriorityUpdate(label, config)` with `config` one of
`"lazy_priority_update"`, `"eager_priority_update"`,
`"eager_priority_update_with_merge"`, and
`configApplyPriorityUpdateDelta(label, int_delta)` configure priority-based
(ordered) traversal.
