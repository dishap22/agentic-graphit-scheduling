"""Validate a GraphIt schedule by actually compiling it with graphitc.

Four outcomes, all empirically distinguishable on this machine:

  OK                    schedule applied; generated C++ differs from baseline
  NO_OP_EQUALS_DEFAULT  every label is valid and every value accepted, but the
                        codegen equals the no-schedule baseline because the
                        schedule requests exactly GraphIt's defaults (which for
                        BFS are SparsePush + serial). NOT an error: the model
                        deliberately chose the default configuration.
  SILENT_FALLBACK       codegen equals the baseline AND the schedule names a
                        label the algorithm does not contain (e.g. "s99").
                        GraphIt ignores such commands without erroring, so this
                        is a FAILURE that is invisible without this check.
  SCHEDULE_SYNTAX_ERROR the schedule is not valid C++ in graphitc's throwaway
                        driver -- i.e. malformed scheduling code.
  SCHEDULE_REJECTED     driver built but graphitc rejected the schedule at
                        apply time (e.g. an invalid enum like "TurboPush").

NOTE: graphitc.py writes fixed filenames (compile.cpp/compile.exe) into
build/bin, so validations must run SERIALLY. Do not parallelize.
"""
import hashlib, os, re, shutil, subprocess, sys

from config import BUILD_BIN, APPS, RESULTS

GRAPHITC   = os.path.join(BUILD_BIN, "graphitc.py")
THROWAWAY  = os.path.join(BUILD_BIN, "compile.exe" if os.name == "nt" else "compile.o")
CODEGEN_DIR = os.path.join(RESULTS, "codegen")

OK, SILENT_FALLBACK = "OK", "SILENT_FALLBACK"
NO_OP = "NO_OP_EQUALS_DEFAULT"
_LABEL = re.compile(r'(?:configApply\w+|setApply|configIntersection|configParForGrainSize)\s*\(\s*"([^"]+)"')


def labels_in_algo(algo_path):
    with open(algo_path, encoding="utf-8", errors="replace") as fh:
        return set(re.findall(r"#(s\d+)#", fh.read()))


def labels_in_schedule(schedule_text):
    return set(_LABEL.findall(schedule_text or ""))
SYNTAX, REJECTED    = "SCHEDULE_SYNTAX_ERROR", "SCHEDULE_REJECTED"
NO_OUTPUT           = "ERROR_NO_OUTPUT"


def _run(args, timeout=300):
    p = subprocess.run([sys.executable] + args, cwd=BUILD_BIN, timeout=timeout,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, errors="replace")
    return p.returncode, p.stdout


def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def baseline_cpp(algo_path):
    """Generate (once) the no-schedule codegen for an algorithm. Cached."""
    os.makedirs(CODEGEN_DIR, exist_ok=True)
    name = os.path.splitext(os.path.basename(algo_path))[0]
    dest = os.path.join(CODEGEN_DIR, "_baseline_{0}.cpp".format(name))
    if os.path.exists(dest):
        return dest
    rc, out = _run([GRAPHITC, "-f", algo_path, "-o", dest])
    if rc != 0 or not os.path.exists(dest):
        raise RuntimeError("baseline codegen failed for {0}:\n{1}".format(algo_path, out[-2000:]))
    return dest


def validate(algo_path, schedule_text, tag):
    """Compile algo+schedule. Returns a dict describing the outcome."""
    os.makedirs(CODEGEN_DIR, exist_ok=True)
    base = baseline_cpp(algo_path)
    sched_path = os.path.join(RESULTS, "schedules", tag + ".gt")
    os.makedirs(os.path.dirname(sched_path), exist_ok=True)
    with open(sched_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(schedule_text if schedule_text.endswith("\n") else schedule_text + "\n")

    cpp_path = os.path.join(CODEGEN_DIR, tag + ".cpp")
    for stale in (cpp_path, THROWAWAY):
        if os.path.exists(stale):
            os.remove(stale)

    try:
        rc, out = _run([GRAPHITC, "-a", algo_path, "-f", sched_path, "-o", cpp_path])
    except subprocess.TimeoutExpired:
        return {"outcome": "TIMEOUT", "tag": tag, "schedule_file": sched_path,
                "cpp_file": None, "log": "graphitc timed out"}

    built = os.path.exists(THROWAWAY)
    res = {"tag": tag, "schedule_file": sched_path, "returncode": rc,
           "throwaway_built": built, "cpp_file": None,
           "baseline_cpp": base, "log": out[-4000:]}

    if rc != 0:
        # The driver failing to BUILD means the scheduling code itself is
        # malformed; failing to RUN means graphitc rejected the schedule.
        res["outcome"] = REJECTED if built else SYNTAX
        if os.path.exists(cpp_path):
            os.remove(cpp_path)          # partial output, not trustworthy
        return res

    if not os.path.exists(cpp_path):
        res["outcome"] = NO_OUTPUT
        return res

    # GraphIt calls exit(0) -- SUCCESS -- after printing "unrecognized schedule
    # for apply: <value>" (high_level_schedule.cpp:381). The output file is
    # created but left empty, so returncode alone says the schedule was fine
    # when it was actually refused. Treat empty codegen as a rejection.
    with open(cpp_path, encoding="utf-8", errors="replace") as _fh:
        _is_empty = not _fh.read().strip()
    if _is_empty:                      # remove only after the handle is closed
        res["outcome"] = REJECTED
        res["reject_mode"] = "exit0_empty_output"
        res["cpp_file"] = None
        os.remove(cpp_path)
        return res

    res["cpp_file"] = cpp_path
    res["cpp_sha256"] = _sha(cpp_path)
    res["reject_mode"] = None
    res["baseline_sha256"] = _sha(base)
    if res["cpp_sha256"] != res["baseline_sha256"]:
        res["outcome"] = OK
    else:
        # Identical to baseline. Two very different causes: the schedule named
        # a label that does not exist (failure), or it asked for exactly the
        # defaults (a legitimate choice). Distinguish them.
        known = labels_in_algo(algo_path)
        used = labels_in_schedule(schedule_text)
        unknown = sorted(used - known)
        res["labels_used"] = sorted(used)
        res["labels_unknown"] = unknown
        res["outcome"] = SILENT_FALLBACK if unknown else NO_OP
    res["cpp_lines"] = sum(1 for _ in open(cpp_path, encoding="utf-8", errors="replace"))
    return res


if __name__ == "__main__":
    algo = os.path.join(APPS, "bfs.gt")
    cases = {
        "selftest_good": 'schedule:\n    program->configApplyDirection("s1", "SparsePush-DensePull");\n',
        "selftest_bad_syntax": 'schedule:\n    program->configApplyDirection("s1", "SparsePush"\n',
        "selftest_bad_value": 'schedule:\n    program->configApplyDirection("s1", "TurboPush");\n',
        "selftest_bad_label": 'schedule:\n    program->configApplyDirection("s99", "DensePull");\n',
        "selftest_default_noop": 'schedule:\n    program->configApplyDirection("s1", "SparsePush")->configApplyParallelization("s1", "serial");\n',
        "selftest_exit0_empty": 'schedule:\n    program->configApplyDeduplication("s1", "disable");\n',
    }
    expect = {"selftest_good": OK, "selftest_bad_syntax": SYNTAX,
              "selftest_bad_value": REJECTED, "selftest_bad_label": SILENT_FALLBACK,
              "selftest_default_noop": NO_OP, "selftest_exit0_empty": REJECTED}
    fails = 0
    for tag, txt in cases.items():
        r = validate(algo, txt, tag)
        good = r["outcome"] == expect[tag]
        fails += 0 if good else 1
        print("{0:24s} -> {1:22s} {2}".format(tag, r["outcome"], "ok" if good else "MISMATCH (expected %s)" % expect[tag]))
    print("\nself-test:", "PASS" if not fails else "%d FAILURES" % fails)
    sys.exit(1 if fails else 0)
