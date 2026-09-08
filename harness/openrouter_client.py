"""Minimal OpenRouter chat client + connectivity smoke test.

Usage:
    python openrouter_client.py --test          # trivial prompt to both models
"""
import argparse, json, os, time, urllib.error, urllib.request

from config import MODELS, SUPPORTS, OPENROUTER_URL, api_key


class LLMError(RuntimeError):
    pass


def _load_dotenv():
    """Load .env if present, without overwriting a key already in the env."""
    p = os.path.join(os.path.dirname(__file__), "..", ".env")
    if not os.path.exists(p):
        return
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def chat(model_slug, prompt, temperature=None, seed=None, reasoning_effort=None,
         max_tokens=4096,
         timeout=300, retries=3):
    """One chat completion. Returns (text, meta).

    Sampling parameters are only sent when the model actually supports them;
    OpenRouter drops unsupported ones silently, which would otherwise make a
    "temperature=0" row a lie. `meta` records exactly what was sent.
    """
    caps = SUPPORTS.get(model_slug, {})
    body = {"model": model_slug,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens}

    sent, dropped = {}, {}
    for name, val in (("temperature", temperature), ("seed", seed),
                      ("reasoning_effort", reasoning_effort)):
        if val is None:
            continue
        if not caps.get(name):
            dropped[name] = val
            continue
        if name == "reasoning_effort":
            body["reasoning"] = {"effort": val}   # OpenRouter's unified form
        else:
            body[name] = val
        sent[name] = val

    payload = json.dumps(body).encode("utf-8")
    last = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            OPENROUTER_URL, data=payload,
            headers={"Authorization": "Bearer " + api_key(),
                     "Content-Type": "application/json",
                     "X-Title": "graphit-schedule-pilot"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            last = "HTTP {0}: {1}".format(e.code, detail)
            if e.code in (408, 429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise LLMError(last)
        except Exception as e:                      # noqa: BLE001
            last = "{0}: {1}".format(type(e).__name__, e)
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise LLMError(last)

    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    meta = {"model_slug": model_slug,
            "model_returned": data.get("model"),
            "params_sent": sent,
            "params_dropped_unsupported": dropped,
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage", {}),
            "latency_s": round(time.time() - t0, 2),
            "generation_id": data.get("id")}
    return text, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="smoke-test both models")
    a = ap.parse_args()
    _load_dotenv()
    if not a.test:
        ap.error("nothing to do; pass --test")

    ok = True
    for short, slug in MODELS.items():
        print("--- {0}  ({1})".format(short, slug))
        try:
            txt, meta = chat(slug, "Reply with exactly the word: PONG",
                             max_tokens=2048)
            print("    reply   : {0!r}".format(txt.strip()[:80]))
            print("    finish  : {0}   latency: {1}s".format(
                meta["finish_reason"], meta["latency_s"]))
            print("    usage   : {0}".format(meta["usage"]))
            if meta["params_dropped_unsupported"]:
                print("    DROPPED : {0}".format(meta["params_dropped_unsupported"]))
            if not txt.strip():
                print("    WARNING : empty content")
                ok = False
        except LLMError as e:
            print("    FAILED  : {0}".format(e))
            ok = False
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
