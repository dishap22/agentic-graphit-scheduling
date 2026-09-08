"""Pilot loop: prompt -> LLM -> extract -> validate -> log.

Output format: JSON Lines (results/pilot.jsonl), one object per trial, plus a
full audit record per trial in results/raw/<tag>.json containing the exact
prompt, the raw response, and the extracted schedule.

Validation runs graphitc SERIALLY (fixed filenames in build/bin) -- do not
parallelize. There are no runtimes in this log: generated C++ cannot be built
on this machine (32-bit MinGW, no sys/mman.h), so the pilot measures schedule
validity and content, not performance.

Usage:
    python run_pilot.py --dry-run          # build prompts, no API calls
    python run_pilot.py                    # full pilot
"""
import argparse, datetime, hashlib, json, os, sys, traceback

from config import MODELS, RESULTS, algo_path, algo_labels
import openrouter_client as orc
from extract import extract_schedule, ExtractError
from prompt import build_prompt
from reference import compare_to_reference
from validate_schedule import validate

JSONL = os.path.join(RESULTS, "pilot.jsonl")
RAW = os.path.join(RESULTS, "raw")
PROMPTS = os.path.join(RESULTS, "prompts")

# The prompt varies ONLY by (algo, graph) -- not by model, effort or sample.
# Build it once per pair, write one copy to results/prompts/, and have every
# row reference it by sha. Storing 20 identical 8 KB copies helped nobody.
_PROMPT_CACHE = {}


def get_prompt(algo, graph):
    """Return (text, sha, path). Cached; written to disk exactly once."""
    key = (algo, graph)
    if key not in _PROMPT_CACHE:
        text = build_prompt(algo, graph)
        sha = hashlib.sha256(text.encode()).hexdigest()[:16]
        os.makedirs(PROMPTS, exist_ok=True)
        path = os.path.join(PROMPTS, "{0}__{1}__{2}.txt".format(algo, graph, sha))
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8", newline=chr(10)) as fh:
                fh.write(text)
        _PROMPT_CACHE[key] = (text, sha, path)
    return _PROMPT_CACHE[key]


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def run_trial(model_short, slug, graph, effort, idx, algo, dry):
    tag = "{0}__{1}__{2}__n{3}".format(model_short.replace(".", "_"), graph, effort, idx)
    apath = algo_path(algo)
    with open(apath, "rb") as _fh:
        asha = hashlib.sha256(_fh.read()).hexdigest()[:16]
    prompt_text, prompt_sha, prompt_file = get_prompt(algo, graph)
    row = {"run_id": tag, "timestamp": now(), "algo": algo,
           "algo_file": apath, "algo_sha256": asha, "graph": graph,
           "model": model_short, "model_slug": slug, "reasoning_effort": effort,
           "sample_idx": idx,
           "prompt_sha256": prompt_sha,
           "prompt_file": os.path.relpath(prompt_file, RESULTS),
           "prompt_chars": len(prompt_text)}
    if dry:
        row["status"] = "DRY_RUN"
        return row, {"prompt_file": row["prompt_file"], "prompt_sha256": prompt_sha}

    audit = {"prompt_file": row["prompt_file"], "prompt_sha256": prompt_sha}
    try:
        text, meta = orc.chat(slug, prompt_text, reasoning_effort=effort, max_tokens=8192)
    except orc.LLMError as e:
        row.update(status="API_ERROR", error=str(e)[:400])
        return row, audit
    audit["raw_response"] = text
    row.update(usage=meta.get("usage"), latency_s=meta.get("latency_s"),
               finish_reason=meta.get("finish_reason"),
               params_sent=meta.get("params_sent"),
               params_dropped_unsupported=meta.get("params_dropped_unsupported"),
               generation_id=meta.get("generation_id"),
               response_chars=len(text))

    try:
        sched, how = extract_schedule(text)
    except ExtractError as e:
        row.update(status="PARSE_FAIL", parse_error=str(e))
        return row, audit
    audit["extracted_schedule"] = sched
    row.update(status="EXTRACTED", extraction_method=how,
               schedule_text=sched.strip())

    try:
        v = validate(apath, sched, tag)
    except Exception as e:                                   # noqa: BLE001
        row.update(status="VALIDATOR_ERROR", error=repr(e)[:300])
        return row, audit
    row.update(status=v["outcome"], validation=
               {k: v.get(k) for k in ("outcome", "returncode", "throwaway_built",
                                      "cpp_file", "cpp_lines", "cpp_sha256")})
    audit["validator_log"] = v.get("log", "")[-3000:]
    row["memorization"] = compare_to_reference(algo, graph, sched, algo_labels(algo))
    return row, audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="bfs_benchmark")
    ap.add_argument("--graphs", nargs="+", default=["rmat10"])
    ap.add_argument("--efforts", nargs="+", default=["low", "high"])
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    os.makedirs(RAW, exist_ok=True)
    orc._load_dotenv()
    build_prompt(a.algo, a.graphs[0])          # fail fast on unfilled machine.json

    total = len(MODELS) * len(a.graphs) * len(a.efforts) * a.samples
    print("{0} trials -> {1}".format(total, JSONL))
    done = 0
    with open(JSONL, "a", encoding="utf-8") as log:
        for graph in a.graphs:
            for short, slug in MODELS.items():
                for effort in a.efforts:
                    for i in range(1, a.samples + 1):
                        done += 1
                        try:
                            row, audit = run_trial(short, slug, graph, effort, i, a.algo, a.dry_run)
                        except Exception:                     # noqa: BLE001
                            row = {"run_id": "?", "status": "HARNESS_ERROR",
                                   "traceback": traceback.format_exc()[-1500:]}
                            audit = {}
                        log.write(json.dumps(row) + "\n"); log.flush()
                        if audit:
                            with open(os.path.join(RAW, row["run_id"] + ".json"), "w",
                                      encoding="utf-8") as fh:
                                json.dump(audit, fh, indent=2)
                        flag = (row.get("memorization") or {}).get("memorization_flag")
                        print("[{0}/{1}] {2:52s} {3}{4}".format(
                            done, total, row.get("run_id", "?"), row.get("status"),
                            "  <<< " + flag if flag else ""))
    print("\ndone. rows appended to", JSONL)


if __name__ == "__main__":
    main()
