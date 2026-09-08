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

    collected, seen_sched = [], False
    for line in body.splitlines():
        s = line.strip()
        if s.lower().startswith("schedule:"):
            seen_sched = True
            rest = s[len("schedule:"):].strip()
            if rest:
                collected.append(rest)
            continue
        if not s or s.startswith("%") or s.startswith("//"):
            continue
        collected.append(s)
    if not seen_sched:
        how += " (+synthesized `schedule:` header)"

    # Statements are delimited by ';', NOT by newlines. A `program->a()->b();`
    # chain is routinely wrapped across several lines, which is valid C++ and
    # valid GraphIt. Splitting on newlines rejects correct schedules.
    joined = " ".join(collected).strip()
    if joined and not joined.endswith(";"):
        how += " (+added trailing semicolon)"
    stmts = [re.sub(r"\s+", " ", p).strip() for p in joined.split(";")]
    stmts = [p for p in stmts if p]
    if not stmts:
        raise ExtractError("no schedule statements survived cleaning")

    out = "schedule:\n" + "\n".join("    " + s + ";" for s in stmts) + "\n"
    unbal = out.count("(") - out.count(")")
    if unbal:
        raise ExtractError("unbalanced parentheses (delta={0})".format(unbal))
    notcall = [s for s in stmts if not STMT.search(s)]
    if notcall:
        raise ExtractError("not a scheduling statement: {0!r}".format(notcall[0][:70]))
    return out, how


if __name__ == "__main__":
    cases = {
        "fenced cpp": '''Here you go:\n```cpp\nschedule:\n    program->configApplyDirection("s1", "DensePull");\n```\nThat should help.''',
        "no lang tag": '''```\nprogram->configApplyDirection("s1", "SparsePush");\n```''',
        "unfenced": 'program->configApplyDirection("s1", "DensePush");',
        "prose only": "I would recommend using a pull-based traversal.",
        "unbalanced": '```\nprogram->configApplyDirection("s1", "DensePull";\n```',
        "no semicolon": '```\nprogram->configApplyDirection("s1", "DensePull")\n```',
        # The real failure from pilot v3: a -> chain wrapped across lines.
        "multiline chain": '```\nschedule:\n    program->configApplyDirection("s1", "SparsePush")\n           ->configApplyParallelization("s1", "serial");\n    program->configApplyDeduplication("s1", "disable_deduplication");\n```',
        "prose between": '```\nschedule:\n    program->configApplyDirection("s1", "DensePull");\n    // pick 4 segments\n    program->configApplyNumSSG("s1", "fixed-vertex-count", 4, "DensePull");\n```',
    }
    for name, txt in cases.items():
        try:
            s, how = extract_schedule(txt)
            print("{0:14s} -> OK via {1}\n{2}".format(name, how, "\n".join("                 " + l for l in s.strip().splitlines())))
        except ExtractError as e:
            print("{0:14s} -> PARSE_FAIL: {1}".format(name, e))
