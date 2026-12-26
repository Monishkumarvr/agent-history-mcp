"""
Where the tokens went, from the per-call usage in the api_calls table.

Numbers only (no transcript text): cache hit rate by source and model, cache
misses after idle gaps, price-weighted cost shares for Claude, what each
compaction cost, and an upper bound on how many tokens big tool outputs cost
by being re-sent on every later call until the next compaction.
"""

from __future__ import annotations

import json
import statistics
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import PurePath

from .analytics import _fmt_tokens
from .graph import HistoryGraphIndex, session_filters
from .model import parse_ts

CACHE_TTL_SECONDS = 300      # Claude's shortest cache lifetime; only gaps longer than this can lose the cache
# Anthropic's price of each token kind relative to the same model's input price.
# ponytail: Claude only, and no absolute prices, so rows of different models don't compare in money.
CLAUDE_WEIGHTS = {"cache_read": 0.1, "cache_write_5m": 1.25, "cache_write_1h": 2, "output": 5, "input": 1}
CHARS_PER_TOKEN = 4          # ponytail: rough English/code average, no tokenizer


def _prompt(call: dict) -> int:
    return call["input"] + call["cache_read"] + call["cache_write_5m"] + call["cache_write_1h"]


def _pct(part: float, whole: float) -> str:
    return f"{part / whole:.0%}" if whole else "-"


def token_report(
    index: HistoryGraphIndex,
    sources: list[str] | None = None,
    project: str | None = None,
    days_back: int | None = None,
    top: int = 10,
) -> str:
    clauses, params = session_filters(sources, project, days_back)
    where = " AND ".join(clauses) or "1=1"
    conn = index.conn
    sessions = {
        r["session_key"]: r for r in conn.execute(
            f"SELECT session_key, session_id, source, project, cwd FROM sessions s WHERE {where}", params)
    }
    calls: dict[str, list[dict]] = defaultdict(list)
    for r in conn.execute(
        f"SELECT a.* FROM api_calls a JOIN sessions s USING(session_key) WHERE {where} ORDER BY a.session_key, a.idx", params
    ):
        calls[r["session_key"]].append(dict(r))
    if not calls:
        return "No per-call token usage indexed for this scope (run `agent-history refresh`)."
    # Tool outputs with a known full size, and compaction markers.
    marks: dict[str, list[tuple[str, str, dict]]] = defaultdict(list)
    for r in conn.execute(
        f"SELECT e.session_key, e.ts, e.tool, e.meta FROM events e JOIN sessions s USING(session_key) "
        f"WHERE {where} AND (e.meta LIKE '%out_chars%' OR e.meta LIKE '%\"compact\"%') ORDER BY e.session_key, e.idx", params
    ):
        meta = json.loads(r["meta"])
        if not meta.get("sidechain"):  # a subagent's output sits in the subagent's context, not the main one
            marks[r["session_key"]].append((r["ts"] or "", r["tool"] or "?", meta))

    by_source: dict[str, list[dict]] = defaultdict(list)
    by_model: dict[str, list[dict]] = defaultdict(list)
    by_side: dict[str, list[dict]] = defaultdict(list)
    idle = defaultdict(lambda: [0, 0, 0])       # source -> [gaps, gaps that lost the cache, tokens written again]
    compactions: dict[str, list[tuple[int, int]]] = defaultdict(list)
    resent = defaultdict(lambda: [0, 0, 0])     # tool -> [outputs, chars, est. tokens re-sent]
    per_session = []

    for key, rows in calls.items():
        source = sessions[key]["source"]
        by_source[source].extend(rows)
        for c in rows:
            by_model[c["model"] or "?"].append(c)
            by_side[f"{source} {'subagents' if c['sidechain'] else 'main'}"].append(c)
        main = [c for c in rows if not c["sidechain"]]
        for prev, cur in zip(main, main[1:]):
            a, b = parse_ts(prev["ts"]), parse_ts(cur["ts"])
            if a and b and (b - a).total_seconds() > CACHE_TTL_SECONDS:
                idle[source][0] += 1
                written = cur["cache_write_5m"] + cur["cache_write_1h"]
                # Lost = most of the previous prompt did not come back from cache (a 1-hour cache survives short gaps).
                # ponytail: a compaction inside the gap also looks like a loss; it adds only the small new context.
                if written and cur["cache_read"] < _prompt(prev) / 2:
                    idle[source][1] += 1
                    idle[source][2] += min(written, _prompt(prev))
        call_ts = [c["ts"] or "" for c in main]
        compact_ts = []
        for ts, _tool, meta in marks.get(key, ()):
            if meta.get("signal") == "compact":
                compact_ts.append(ts)
                if meta.get("pre_tokens"):
                    compactions[source].append((meta["pre_tokens"], meta.get("post_tokens") or 0))
        for ts, tool, meta in marks.get(key, ()):
            if "out_chars" not in meta:
                continue
            # The output rides along in every later call until a compaction drops it.
            nxt = compact_ts[bisect_right(compact_ts, ts)] if bisect_right(compact_ts, ts) < len(compact_ts) else None
            later = (bisect_left(call_ts, nxt) if nxt else len(call_ts)) - bisect_right(call_ts, ts)
            stat = resent[tool]
            stat[0] += 1
            stat[1] += meta["out_chars"]
            stat[2] += meta["out_chars"] // CHARS_PER_TOKEN * max(0, later)
        per_session.append((sum(_prompt(c) for c in rows), key))

    def table(title: str, groups: dict[str, list[dict]], limit: int) -> list[str]:
        lines = ["", f"## {title}",
                 f"{'':<28} {'CALLS':>7} {'PROMPT':>8} {'HIT%':>5} {'WRITE':>8} {'UNCACHED':>9} {'OUT':>8} {'REASON':>8}"]
        ranked = sorted(groups.items(), key=lambda kv: -sum(_prompt(c) for c in kv[1]))[:limit]
        for name, rows in ranked:
            prompt = sum(_prompt(c) for c in rows)
            write = sum(c["cache_write_5m"] + c["cache_write_1h"] for c in rows)
            label = name if len(name) <= 28 else name[:27] + "…"
            lines.append(
                f"{label:<28} {len(rows):>7} {_fmt_tokens(prompt):>8} {_pct(sum(c['cache_read'] for c in rows), prompt):>5} "
                f"{_fmt_tokens(write):>8} {_fmt_tokens(sum(c['input'] for c in rows)):>9} "
                f"{_fmt_tokens(sum(c['output'] for c in rows)):>8} {_fmt_tokens(sum(c['reasoning'] for c in rows)):>8}"
            )
        return lines

    all_calls = [c for rows in calls.values() for c in rows]
    total_prompt = sum(_prompt(c) for c in all_calls)
    lines = [
        "# Token report",
        f"{len(all_calls)} model calls in {len(calls)} sessions · prompt {_fmt_tokens(total_prompt)} "
        f"({_pct(sum(c['cache_read'] for c in all_calls), total_prompt)} read from cache) · "
        f"output {_fmt_tokens(sum(c['output'] for c in all_calls))}",
        "PROMPT = everything sent in (uncached + cache read + cache write). HIT% = share read from cache.",
    ]
    lines += table("By source", by_source, len(by_source))
    lines += table("By model", by_model, top)

    lines += table("Main conversation vs subagents", by_side, len(by_side))

    claude = {name: rows for name, rows in by_side.items() if name.startswith("claude ")}
    for c in by_source.get("claude", ()):
        claude.setdefault(c["model"] or "?", []).append(c)
    if claude:
        lines += ["", "## Claude cost shares (tokens weighted by price)",
                  f"{'':<28} {'COST':>8} {'READ':>5} {'WRITE5M':>8} {'WRITE1H':>8} {'OUT':>5} {'UNCACHED':>9}"]
        for name, rows in sorted(claude.items(), key=lambda kv: (not kv[0].startswith("claude "), -len(kv[1])))[:top + 2]:
            cost = {k: w * sum(c[k] for c in rows) for k, w in CLAUDE_WEIGHTS.items()}
            total = sum(cost.values())
            label = name if len(name) <= 28 else name[:27] + "…"
            lines.append(f"{label:<28} {_fmt_tokens(total):>8} {_pct(cost['cache_read'], total):>5} "
                         f"{_pct(cost['cache_write_5m'], total):>8} {_pct(cost['cache_write_1h'], total):>8} "
                         f"{_pct(cost['output'], total):>5} {_pct(cost['input'], total):>9}")
        lines.append("COST is in input-token equivalents of that row's own model (cache read 0.1x, 5-min write 1.25x, "
                     "1-hour write 2x, output 5x), so compare shares across rows, not COST.")

    if any(row[0] for row in idle.values()):
        lines += ["", f"## Idle gaps over {CACHE_TTL_SECONDS // 60} min in the main conversation"]
        for source, (gaps, lost, written) in sorted(idle.items()):
            if any(c["cache_write_5m"] or c["cache_write_1h"] for c in by_source[source]):
                after = f"cache lost after {lost}, {_fmt_tokens(written)} tokens written to cache again"
            else:
                after = "cache writes not reported"
            lines.append(f"- {source}: {gaps} gaps, {after}")

    if compactions:
        lines += ["", "## Compactions (context size before → after)"]
        for source, pairs in sorted(compactions.items()):
            pre = [p for p, _ in pairs]
            post = [q for _, q in pairs if q]
            after = f" → median {_fmt_tokens(statistics.median(post))}" if post else ""
            lines.append(f"- {source}: {len(pairs)} compactions, median {_fmt_tokens(statistics.median(pre))}{after}")

    if resent:
        lines += ["", "## Large tool outputs in the main conversation, re-sent until the next compaction (upper bound)",
                  f"{'TOOL':<28} {'OUTPUTS':>8} {'SIZE':>8} {'RE-SENT':>9}"]
        for tool, (n, chars, tokens) in sorted(resent.items(), key=lambda kv: -kv[1][2])[:top]:
            lines.append(f"{tool[:28]:<28} {n:>8} {_fmt_tokens(chars / CHARS_PER_TOKEN):>8} {_fmt_tokens(tokens):>9}")
        lines.append("Size is in tokens (chars/4). Upper bound: assumes nothing trims the output early. Re-sent tokens "
                     "are mostly cache reads, about a tenth of the input price; Codex trims output before the model "
                     "sees it, so its rows overstate.")

    lines += ["", f"## Biggest sessions by prompt tokens",
              f"{'SESSION':<10} {'SOURCE':<8} {'PROJECT':<24} {'CALLS':>6} {'PROMPT':>8} {'HIT%':>5}"]
    for prompt, key in sorted(per_session, reverse=True)[:top]:
        row, rows = sessions[key], calls[key]
        name = PurePath(row["project"] or row["cwd"] or "?").name[:24]
        lines.append(f"{row['session_id'][:8]:<10} {row['source']:<8} {name:<24} {len(rows):>6} "
                     f"{_fmt_tokens(prompt):>8} {_pct(sum(c['cache_read'] for c in rows), prompt):>5}")
    return "\n".join(lines)
