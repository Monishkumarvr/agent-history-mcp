"""
Benchmark local retrieval paths for agent-history-mcp.

The benchmark is intentionally local and reproducible:
- no network calls
- no model calls
- uses real Codex/Claude history paths unless overridden
- uses a temporary SQLite index unless --db-path is provided
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_history_mcp.analysis import analyze_sessions, load_sessions  # noqa: E402
from agent_history_mcp.graph import HistoryGraphIndex  # noqa: E402
from agent_history_mcp.parsers import parse_claude_sessions, parse_codex_sessions  # noqa: E402
from agent_history_mcp.search import search_smart  # noqa: E402
from agent_history_mcp.skills import suggest_skill_candidates  # noqa: E402


DEFAULT_QUERIES = [
    "history search index",
    "git push",
    "permission denied",
    "pytest fixture",
    "redis migration timeout",
    "azure deployment",
    "CUDA illegal address",
]


@dataclass
class QueryResult:
    query: str
    search_ms: float
    search_hits: int


def _ms(seconds: float) -> float:
    return seconds * 1000


def _now() -> float:
    return time.perf_counter()


def _load_sessions(codex_path: Path, claude_path: Path) -> list[dict]:
    sessions = []
    if codex_path.is_dir():
        sessions.extend(parse_codex_sessions(codex_path))
    if claude_path.is_dir():
        sessions.extend(parse_claude_sessions(claude_path))
    return sessions


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def run_benchmark(args: argparse.Namespace) -> str:
    codex_path = Path(args.codex_path).expanduser()
    claude_path = Path(args.claude_path).expanduser()
    queries = args.query or DEFAULT_QUERIES

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if args.db_path:
        db_path = Path(args.db_path).expanduser()
        if db_path.exists() and args.rebuild:
            db_path.unlink()
    else:
        temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(temp_dir.name) / "history_graph.sqlite"

    try:
        load_start = _now()
        sessions = _load_sessions(codex_path, claude_path)
        load_ms = _ms(_now() - load_start)

        messages = sum(len(session["messages"]) for session in sessions)
        chars = sum(len(msg["text"]) for session in sessions for msg in session["messages"])

        index = HistoryGraphIndex(db_path)
        try:
            cold_start = _now()
            stats = index.refresh(codex_path if codex_path.is_dir() else None, claude_path if claude_path.is_dir() else None)
            cold_ms = _ms(_now() - cold_start)

            warm_start = _now()
            warm_stats = index.refresh(codex_path if codex_path.is_dir() else None, claude_path if claude_path.is_dir() else None)
            warm_refresh_ms = _ms(_now() - warm_start)

            query_results: list[QueryResult] = []
            for query in queries:
                search_times = []
                search_hits = []

                for _ in range(args.repeat):
                    search_start = _now()
                    search_hits = search_smart(index, query, ["codex", "claude"], args.max_results)
                    search_times.append(_ms(_now() - search_start))

                query_results.append(QueryResult(
                    query=query,
                    search_ms=_mean(search_times),
                    search_hits=len({(hit.source, hit.session_id) for hit in search_hits}),
                ))

            skill_start = _now()
            candidates = suggest_skill_candidates(index, ["codex", "claude"], max_candidates=5, min_sessions=2)
            skill_ms = _ms(_now() - skill_start)

            analysis_start = _now()
            scorecards = analyze_sessions(load_sessions(index, ["codex", "claude"], days_back=30))
            analysis_ms = _ms(_now() - analysis_start)

        finally:
            index.close()

        return _format_markdown(
            codex_path=codex_path,
            claude_path=claude_path,
            sessions=len(sessions),
            messages=messages,
            chars=chars,
            load_ms=load_ms,
            cold_ms=cold_ms,
            warm_refresh_ms=warm_refresh_ms,
            stats=stats.as_dict(),
            warm_stats=warm_stats.as_dict(),
            query_results=query_results,
            skill_ms=skill_ms,
            skill_candidates=len(candidates),
            analysis_ms=analysis_ms,
            scorecards=len(scorecards),
            repeat=args.repeat,
            max_results=args.max_results,
        )
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def _format_markdown(
    *,
    codex_path: Path,
    claude_path: Path,
    sessions: int,
    messages: int,
    chars: int,
    load_ms: float,
    cold_ms: float,
    warm_refresh_ms: float,
    stats: dict,
    warm_stats: dict,
    query_results: list[QueryResult],
    skill_ms: float,
    skill_candidates: int,
    analysis_ms: float,
    scorecards: int,
    repeat: int,
    max_results: int,
) -> str:
    lines = [
        "## Local Benchmark Results",
        "",
        "Benchmarks are local-machine measurements, not universal claims. They use the saved Codex/Claude JSONL history on the test machine and a temporary index.",
        "",
        f"- Corpus: {sessions} sessions, {messages} parsed messages, {chars:,} message characters",
        f"- Codex path: `{codex_path}`",
        f"- Claude path: `{claude_path}`",
        f"- Query repeat count: {repeat}; max results per query: {max_results}",
        "",
        "| Operation | Mean / elapsed time | Notes |",
        "|-----------|---------------------|-------|",
        f"| Parse JSONL sessions | {load_ms:.1f} ms | Full parser pass over both history sources |",
        f"| Cold index build | {cold_ms:.1f} ms | Files seen: {stats['files_seen']}; sessions indexed: {stats['sessions_indexed']} |",
        f"| Warm refresh | {warm_refresh_ms:.1f} ms | Unchanged files: {warm_stats['files_unchanged']}; no JSONL reparse |",
        f"| Skill suggestion pass | {skill_ms:.1f} ms | Returned {skill_candidates} candidates |",
        f"| Session scorecard pass | {analysis_ms:.1f} ms | Scored {scorecards} recent sessions |",
        "",
        "| Query | Search ms | Sessions found |",
        "|-------|-----------|----------------|",
    ]

    for result in query_results:
        lines.append(
            f"| `{result.query}` | {result.search_ms:.2f} | {result.search_hits} |"
        )

    lines.extend([
        "",
        "Interpretation:",
        "- Warm refresh is the main speed win for repeated MCP calls: unchanged history files are checked by metadata instead of reparsed.",
        "- Exact numbers depend on disk speed, Python version, SQLite build, corpus size, and query mix.",
    ])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark agent-history-mcp retrieval paths.")
    parser.add_argument("--codex-path", default=str(Path.home() / ".codex"))
    parser.add_argument("--claude-path", default=str(Path.home() / ".claude"))
    parser.add_argument("--db-path", default="")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--max-results", type=int, default=5)
    parser.add_argument("--query", action="append", help="Query to benchmark. Can be passed multiple times.")
    return parser.parse_args()


def main() -> None:
    print(run_benchmark(parse_args()))


if __name__ == "__main__":
    main()
