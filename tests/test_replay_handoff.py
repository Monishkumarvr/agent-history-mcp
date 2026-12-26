"""The replay test must rebuild the files as they were at the interruption, and reject cases with nothing left to do."""
import importlib.util
import json
import subprocess
from pathlib import Path

spec = importlib.util.spec_from_file_location("replay_handoff", Path(__file__).parents[1] / "benchmarks" / "replay_handoff.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

TEST = "from calc import add\n\n\ndef test_add():\n    assert add(2, 2) == 4\n"


def _case(tmp_path, before, after):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "calc.py").write_text("def add(a, b):\n    return 0\n", encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "start", "--date", "2020-01-01T00:00:00Z"]):
        subprocess.run(git + args, check=True, env={**__import__("os").environ, "GIT_COMMITTER_DATE": "2020-01-01T00:00:00Z"})
    calc, test = str(repo / "calc.py"), str(repo / "tests" / "test_calc.py")

    def edit(t, old, new):
        return [{"type": "assistant", "timestamp": t, "cwd": str(repo), "message": {"content": [{"type": "tool_use", "id": t, "name": "Edit", "input": {"file_path": calc}}]}},
                {"type": "user", "timestamp": t, "toolUseResult": {"filePath": calc, "oldString": old, "newString": new}, "message": {"content": [{"type": "tool_result", "tool_use_id": t, "content": "ok"}]}}]

    t = "2030-01-01T00:00:0{}Z".format
    rows = [{"type": "user", "timestamp": t(0), "cwd": str(repo), "message": {"content": "make add work"}},
            *edit(t(1), "return 0", before), {"type": "system", "subtype": "compact_boundary", "timestamp": t(2)}, *edit(t(3), before, after),
            {"type": "user", "timestamp": t(4), "toolUseResult": {"filePath": test, "content": TEST}, "message": {"content": [{"type": "tool_result", "tool_use_id": "w", "content": "ok"}]}},
            {"type": "assistant", "timestamp": t(5), "message": {"content": [{"type": "tool_use", "id": "p", "name": "Bash", "input": {"command": "python -m pytest -q"}}]}},
            {"type": "user", "timestamp": t(6), "message": {"content": [{"type": "tool_result", "tool_use_id": "p", "content": "1 passed in 0.01s"}]}}]
    log = tmp_path / "session.jsonl"
    log.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    compactions, cases, files = replay.scan(str(log))
    assert (compactions, len(cases)) == (1, 1)
    case = {**cases[0], "id": "x"}
    assert replay.rebuild(case, files) is None
    return case, str(tmp_path / "out")


def test_files_are_rebuilt_at_the_interruption_and_at_the_end(tmp_path):
    case, out = _case(tmp_path, "return a", "return a + b")
    assert "return a\n" in case["frozen"]["calc.py"] and "return a + b" in case["final"]["calc.py"]
    assert case["tests"] == ["tests/test_calc.py"] and "tests/test_calc.py" not in case["frozen"]
    assert replay.verify(case, out) is None


def test_case_with_nothing_left_to_do_is_dropped(tmp_path):
    case, out = _case(tmp_path, "return b + a", "return a + b")
    assert "already passes" in replay.verify(case, out)
