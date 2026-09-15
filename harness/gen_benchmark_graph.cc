// Generate a reproducible R-MAT benchmark graph for the autotuner study.
//
// GraphIt vendors GAPBS's Kronecker/R-MAT generator, its CSR builder and its
// edge-list writer, but not the ~20-line main that ties them together (GAPBS
// upstream calls it converter.cc). This is that main.
//
// Build it against GraphIt's bundled GAPBS headers:
//
//   g++ -std=gnu++1y -O3 -fopenmp \
//       -DOPENMP -I <graphit>/src/runtime_lib \
//       harness/gen_benchmark_graph.cc -o gen_benchmark_graph
//
// One -I only, and it must be runtime_lib itself, not infra_gapbs: intrinsics.h
// includes its siblings as "infra_gapbs/...". -DOPENMP matches how the tuner
// and bench.py build, so parallel.h takes the same branch here.
//
// Then generate a symmetric 2^18-vertex R-MAT with average degree 16:
//
//   ./gen_benchmark_graph -g 18 -k 16 -s -e rmat18_sym.el
//
//   -g <scale>   2^scale vertices
//   -k <degree>  average degree (edges = 2^scale * degree)
//   -s           symmetrize -- REQUIRED for triangle counting
//   -e <file>    write a text edge list
//   -b <file>    write a binary serialized graph (.sg) instead
//
// The generator is seeded (kRandSeed in infra_gapbs/util.h), so the same flags
// reproduce the same graph on any machine. Commit the command, not the file.
//
// WEIGHTS: do NOT use -w here. GraphIt's vendored builder.h has the
// InsertWeights() call commented out (see MakeGraphFromEL, "we never generate
// random weights for user supplied graph"), so a weighted synthetic graph comes
// out with uninitialised weights rather than random ones. Generate the
// unweighted symmetric edge list with this tool, then add weights with
//
//   python3 harness/autotune_study.py --make-weighted rmat18_sym.el --dry-run
//
// which is seeded and deterministic in the same way.

#include <iostream>

// GraphIt's GAPBS headers are NOT standalone. infra_gapbs/graph.h declares a
// member of type julienne::graph<julienne::symmetricVertex>, and that namespace
// is assembled by intrinsics.h immediately before it includes the GAPBS
// headers. Including builder.h or graph.h directly fails with
//   error: 'julienne' does not name a type
// Every GraphIt-generated program includes intrinsics.h and nothing else, so do
// the same. It reaches CLConvert, Builder, Graph and Writer: intrinsics.h pulls
// benchmark.h, which pulls builder.h, graph.h and writer.h.
#include "intrinsics.h"

int main(int argc, char *argv[]) {
  CLConvert cli(argc, argv, "gen_benchmark_graph");
  cli.ParseArgs();

  if (cli.out_weighted()) {
    std::cerr << "refusing -w: GraphIt's builder.h does not insert weights for\n"
                 "synthetic graphs (the InsertWeights call is commented out), so\n"
                 "the weights would be uninitialised. Generate unweighted here,\n"
                 "then use autotune_study.py --make-weighted.\n";
    return 2;
  }
  if (!cli.out_el() && !cli.out_sg()) {
    std::cerr << "nothing to write: pass -e <file.el> or -b <file.sg>\n";
    return 2;
  }
  if (cli.scale() == -1 && cli.filename() == "") {
    std::cerr << "nothing to build: pass -g <scale> to generate, or -f <file>\n";
    return 2;
  }
  if (cli.scale() != -1 && !cli.symmetrize()) {
    // Not fatal -- SSSP is fine on a directed graph -- but triangle counting is
    // not, and that is the likelier reason to be running this.
    std::cerr << "WARNING: no -s, so the output is directed. Triangle counting\n"
                 "         needs a symmetric graph; its count will be wrong.\n";
  }

  Builder b(cli);
  Graph g = b.MakeGraph();
  g.PrintStats();
  Writer w(g);
  w.WriteGraph(cli.out_filename(), cli.out_sg());
  return 0;
}
