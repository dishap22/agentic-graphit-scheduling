"""Central config for the LLM-vs-autotuner pilot."""
import os

# Slugs verified against https://openrouter.ai/api/v1/models on 2026-09-08.
MODELS = {
    "gpt-5.6-sol":   "openai/gpt-5.6-sol",
    "claude-opus-5": "anthropic/claude-opus-5",
}

# Per-model sampling capability, from each model's `supported_parameters`.
# These are NOT symmetric -- see results/NOTES.md. Sending an unsupported
# parameter to OpenRouter is silently dropped, which would make a
# "temperature=0" run indistinguishable from a default-sampling run.
SUPPORTS = {
    "openai/gpt-5.6-sol":      {"temperature": False, "seed": True,  "top_p": False,
                               "reasoning_effort": True},
    "anthropic/claude-opus-5": {"temperature": True,  "seed": False, "top_p": False,
                               "reasoning_effort": True},
}

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

REPO      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "graphit"))
BUILD_BIN = os.path.join(REPO, "build", "bin")
APPS      = os.path.join(REPO, "apps")
RESULTS   = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))


def api_key():
    """Read the key from the environment. Never log or echo the value."""
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not k:
        raise SystemExit(
            "OPENROUTER_API_KEY is not set.\n"
            "  PowerShell:  $env:OPENROUTER_API_KEY = 'sk-or-v1-...'\n"
            "  bash:        export OPENROUTER_API_KEY=sk-or-v1-...\n"
            "Or copy .env.example to .env and fill it in."
        )
    return k


ALGO_DIRS = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "algos"),  # teammate-supplied
    APPS,                                                               # graphit/apps
    os.path.join(REPO, "autotune", "apps"),
]


def algo_path(name):
    """Resolve an algorithm name to a .gt file. Earlier dirs win."""
    for d in ALGO_DIRS:
        c = os.path.join(d, name + ".gt")
        if os.path.exists(c):
            return c
    raise SystemExit("no algorithm file '{0}.gt' in {1}".format(name, ALGO_DIRS))


def algo_labels(name):
    """Set of #sN# labels actually present in the algorithm."""
    import re
    with open(algo_path(name), encoding="utf-8", errors="replace") as fh:
        return set(re.findall(r"#(s\d+)#", fh.read()))
