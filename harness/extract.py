"""Pull a GraphIt schedule out of a raw LLM response.

Parse failures are recorded separately from compile failures (spec item 6):
this module only decides "is there something schedule-shaped here", it never
judges correctness -- that is validate_schedule.py's job.
"""
import re

FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.S)
STMT  = re.compile(r"program\s*->\s*\w+\s*\(")


class ExtractError(ValueError):
    pass


def extract_schedule(text):
    """Return (schedule_text, how). Raises ExtractError if nothing usable."""
    if not text or not text.strip():
        raise ExtractError("empty response")

    blocks = [(lang or "").lower().strip() for lang, _ in FENCE.findall(text)]
    bodies = [b for _, b in FENCE.findall(text)]

    cands = []
    for lang, body in zip(blocks, bodies):
        if STMT.search(body):
            cands.append((body, "fenced[{0}]".format(lang or "no-lang")))
    if not cands and STMT.search(text):
        cands.append((text, "unfenced"))
    if not cands:
        raise ExtractError("no `program->...(` statement found in response")

    body, how = cands[-1] if len(cands) > 1 else cands[0]
    if len(cands) > 1:
        how += " (last of {0} candidate blocks)".format(len(cands))

    lines, seen_sched = [], False
    for line in body.splitlines():
        s = line.strip()
        if s.lower().startswith("schedule:"):
            seen_sched = True
            lines.append("schedule:")
            rest = s[len("schedule:"):].strip()
            if rest:
                lines.append("    " + rest)
            continue
        if not s or s.startswith("%") or s.startswith("//"):
            continue
        lines.append("    " + s if seen_sched else s)

    if not seen_sched:
        stmts = [l.strip() for l in lines if l.strip()]
        lines = ["schedule:"] + ["    " + s for s in stmts]
        how += " (+synthesized `schedule:` header)"

    out = "\n".join(lines).rstrip() + "\n"
    if not STMT.search(out):
        raise ExtractError("no schedule statements survived cleaning")

    unbal = out.count("(") - out.count(")")
    if unbal:
        raise ExtractError("unbalanced parentheses (delta={0})".format(unbal))
    body_lines = [l for l in out.splitlines()[1:] if l.strip()]
    if any(not l.strip().endswith(";") for l in body_lines):
        raise ExtractError("a schedule statement does not end with ';'")
    return out, how


if __name__ == "__main__":
    cases = {
        "fenced cpp": '''Here you go:\n```cpp\nschedule:\n    program->configApplyDirection("s1", "DensePull");\n```\nThat should help.''',
        "no lang tag": '''```\nprogram->configApplyDirection("s1", "SparsePush");\n```''',
        "unfenced": 'program->configApplyDirection("s1", "DensePush");',
        "prose only": "I would recommend using a pull-based traversal.",
        "unbalanced": '```\nprogram->configApplyDirection("s1", "DensePull";\n```',
        "no semicolon": '```\nprogram->configApplyDirection("s1", "DensePull")\n```',
    }
    for name, txt in cases.items():
        try:
            s, how = extract_schedule(txt)
            print("{0:14s} -> OK via {1}\n{2}".format(name, how, "\n".join("                 " + l for l in s.strip().splitlines())))
        except ExtractError as e:
            print("{0:14s} -> PARSE_FAIL: {1}".format(name, e))
