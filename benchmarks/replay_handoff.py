"""Does agent-history-mcp help the next agent finish interrupted work? Test it on your own Claude Code logs.

    python benchmarks/replay_handoff.py                 free: find usable interruptions, print how many were dropped and why
    python benchmarks/replay_handoff.py --run           paid: replay them with `claude -p` (hard cap: --budget dollars per run)

A usable case is a context compaction in the middle of a request, where the agent then edited files and a pytest run
passed. Files are rebuilt from git plus the edits recorded in the logs. A case is kept only if the later test passes on
the finished files and fails on the files as they were at the interruption.

Three ways to resume from the same moment (all get Claude Code's own summary, re-attached files, plan and memory):
  A  nothing more      B  plus this tool (hook text and MCP server)      C  plus a one-page note by the same model
Everything after the interruption is removed: transcripts are cut there and the git copy holds only older commits.

By default the finished test files are put in the copy and named in the prompt. To hide them, pass --specs file.json with
{"<case id>": "what to build, naming only facts that did not exist before the interruption"}.
It is a simulated handoff: the saved context is given to a fresh session as one message.
ponytail: pytest projects and Claude Code compactions only; add a runner per test tool, and Codex logs, when needed.
"""
import argparse, collections, glob, json, math, os, random, re, statistics, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")
CLAUDE = os.path.expanduser(os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude").replace("\\", "/")
PRIVATE = re.compile(r"KEY|TOKEN|SECRET|PASS|DATABASE|_URL|_DSN|^CLAUDE|^AGENT_HISTORY|^ANTHROPIC|_PATH$|^CODEX", re.I)
SECRET_FILE = re.compile(r"(^|/)\.env|\.pem$|credential|secret.*\.(json|txt)$", re.I)
PASSED, FAILED = re.compile(r"\d+ passed"), re.compile(r"\d+ failed|FAILED|Traceback|\d+ error", re.I)
USAGE = ("inputTokens", "cacheCreationInputTokens", "cacheReadInputTokens", "outputTokens", "costUSD")
T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}

lf = lambda s: s.replace("\r\n", "\n") if isinstance(s, str) else None
when = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
same = lambda a, b: a is not None and b is not None and a.rstrip("\n") == b.rstrip("\n")
is_test = lambda p: bool(re.search(r"(^|/)(tests?/|test_)[^/]*", p)) and p.endswith(".py")


def text(c):
    return c if isinstance(c, str) else "\n".join(b.get("text", "") for b in c or [] if isinstance(b, dict))


def scan(path):
    """One transcript -> (compactions, usable interruptions, every recorded file edit/write/full read)."""
    ev, calls, files, cwd = [], {}, [], ""
    for n, line in enumerate(open(path, encoding="utf-8", errors="replace")):
        try: d = json.loads(line)
        except ValueError: continue
        t = d.get("timestamp") or ""; cwd = d.get("cwd") or cwd
        u = d.get("toolUseResult")
        if isinstance(u, dict):
            g = u.get("file") if isinstance(u.get("file"), dict) else {}
            p = (u.get("filePath") or g.get("filePath") or "").replace("\\", "/")
            if p and "oldString" in u: files.append((t, p, "edit", lf(u.get("originalFile")), lf(u["oldString"]), lf(u["newString"]), bool(u.get("replaceAll"))))
            elif p and isinstance(u.get("content"), str): files.append((t, p, "write", lf(u.get("originalFile")), None, lf(u["content"]), False))
            elif p and g.get("content") is not None and g.get("startLine") == 1 and g.get("numLines") == g.get("totalLines"): files.append((t, p, "read", lf(g["content"]), None, None, False))
        if d.get("isSidechain"): continue
        if d.get("subtype") == "compact_boundary": ev.append(("compact", n, t, cwd)); continue
        c = (d.get("message") or {}).get("content") if isinstance(d.get("message"), dict) else None
        blocks = [b for b in c if isinstance(b, dict)] if isinstance(c, list) else []
        if d.get("type") == "user" and not d.get("isMeta") and not d.get("isCompactSummary") and not any(b.get("type") == "tool_result" for b in blocks):
            if text(c).strip() and not text(c).lstrip().startswith("<"): ev.append(("user", n, t, text(c)[:2000]))
        for b in blocks:
            i = b.get("input") or {}
            if b.get("type") == "tool_use" and b["name"] in ("Bash", "PowerShell") and "pytest" in str(i.get("command")): calls[b["id"]] = i["command"]
            elif b.get("type") == "tool_use" and b["name"] in ("Edit", "Write", "MultiEdit"): ev.append(("edit", n, t, i.get("file_path") or ""))
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in calls:
                o = text(b.get("content")); ev.append(("test", n, t, bool(PASSED.search(o)) and not FAILED.search(o) and not b.get("is_error"), calls[b["tool_use_id"]]))
    out = []
    for k, e in enumerate(ev):
        if e[0] != "compact": continue
        edited = []
        for x in ev[k + 1:]:
            if x[0] in ("compact", "user"): break
            if x[0] == "edit": edited.append(x[3])
            if x[0] == "test" and x[3] and edited:
                ask = [y[3] for y in ev[:k] if y[0] == "user"]
                out.append(dict(file=path.replace("\\", "/"), line=e[1], t=e[2], cwd=e[3].replace("\\", "/"), end=x[2], cmd=x[4], edited=edited, ask=ask[-1] if ask else ""))
                break
    return sum(e[0] == "compact" for e in ev), out, files


def git(d, *a):
    r = subprocess.run(["git", "-C", d, *a], capture_output=True)
    return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else None


def committed(root, head, paths):
    """Text of many files at one commit, in one git call."""
    out = subprocess.run(["git", "-C", root, "cat-file", "--batch"], input="".join(f"{head}:{p}\n" for p in paths).encode(), capture_output=True).stdout
    res, i = {}, 0
    for p in paths:
        n = out.index(b"\n", i); size = out[i:n].rsplit(b" ", 1)[-1]
        if size == b"missing": i = n + 1; continue
        res[p] = lf(out[n + 1:n + 1 + int(size)].decode("utf-8", "replace")); i = n + 2 + int(size)
    return res


def step(now, e):
    """Apply one recorded event to a file's text -> (new text, did the record agree with ours)."""
    _, _, kind, orig, old, new, every = e
    if kind == "read": return orig, None if now is None else same(now, orig)
    if kind == "write": return new, None if orig is None or now is None else same(now, orig)
    base = orig if orig is not None else now
    if base is None or old not in base: return None, False
    return base.replace(old, new) if every else base.replace(old, new, 1), now is None or orig is None or same(now, orig)


def rebuild(c, files):
    """Every logged file of the repo at the interruption (frozen) and at the passing test (final)."""
    root = ""
    for d in dict.fromkeys(os.path.dirname(p.replace("\\", "/")) for p in c["edited"]):      # scratch files live outside the repository
        while d and not os.path.isdir(d) and os.path.dirname(d) != d: d = os.path.dirname(d)
        root = root or ((git(d, "rev-parse", "--show-toplevel") or "").strip() if os.path.isdir(d) else "")
    if not root: return "no git repository left"
    head = next((l.split(" ", 1)[0] for l in (git(root, "reflog", "show", "HEAD", "--date=iso-strict", "--format=%H %gd") or "").splitlines()
                 if when(l[l.index("{") + 1:-1]) <= when(c["t"])), None) or (git(root, "log", "--before=" + c["t"], "-1", "--format=%H") or "").strip()
    if not head: return "no commit from before the interruption"
    made = when(git(root, "show", "-s", "--format=%cI", head).strip())
    tracked = {p.lower(): p for p in git(root, "ls-tree", "-r", "--name-only", head).splitlines()}
    by = collections.defaultdict(list); pre = root.lower() + "/"
    for e in files:
        if e[1].lower().startswith(pre) and e[0] <= c["end"]: by[e[1][len(pre):].lower()].append(e)
    frozen, final, old = {}, {}, committed(root, head, [tracked[p] for p in by if p in tracked])
    for low, es in by.items():
        rel = tracked.get(low) or es[0][1][len(pre):]
        now = old.get(rel)
        for e in es:
            if e[0] <= c["t"] and not (low in tracked and when(e[0]) <= made): now, _ = step(now, e)
        start = now
        for e in es:
            if e[0] <= c["t"]: continue
            new, ok = step(now, e)
            if ok is False and now is start and e[3] is not None: start = e[3]      # the log itself shows the older text
            elif ok is False: return "recorded edits do not fit together: " + rel
            elif now is None and start is None and e[2] == "edit": start = e[3]
            now = new if new is not None else now
        if start is not None: frozen[rel] = start
        if now is not None: final[rel] = now
    changed = [p for p in final if not same(final[p], frozen.get(p))]
    tests = sorted(set(re.findall(r"[\w./\\-]*test_\w+\.py", c["cmd"])) | {p for p in changed if is_test(p)})
    tests = sorted({p for p in set(final) | set(tracked.values()) for t in tests if p.endswith(os.path.basename(t))})
    if not [p for p in changed if not is_test(p)]: return "no source file changed after the interruption"
    if not tests: return "no test file could be named"
    c.update(root=root, head=head, frozen=frozen, final=final, tests=tests)


def put(path, s):
    os.makedirs(os.path.dirname(path), exist_ok=True); open(path, "w", encoding="utf-8", newline="\n").write(s)


def checkout(c, d, files):
    """A repository holding only commits up to the interruption, plus the rebuilt files."""
    os.makedirs(d); go = lambda *a, **k: subprocess.run(["git", "-C", d, *a], check=True, capture_output=True, **k)
    go("init", "-q"); go("config", "core.autocrlf", "false")
    go("unpack-objects", "-q", input=subprocess.run(["git", "-C", c["root"], "pack-objects", "--revs", "--stdout", "-q"], input=(c["head"] + "\n").encode(), capture_output=True, check=True).stdout)
    go("checkout", "-q", "-B", "master", c["head"])
    for p, s in files.items():
        if not SECRET_FILE.search(p): put(f"{d}/{p}", s)


def clean_env(**extra):
    return {**{k: v for k, v in os.environ.items() if k.upper() == "PATH" or not PRIVATE.search(k)}, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", **extra}


def pytest(c, d):
    env = clean_env(PYTHONPATH=os.pathsep.join([d, d + "/src"]))
    try: return subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "-q", "-p", "no:cacheprovider", *c["tests"]], cwd=d, env=env, capture_output=True, timeout=120).returncode == 0
    except subprocess.TimeoutExpired: return None


def verify(c, out):
    d = f"{out}/{c['id']}/check"
    if not os.path.isdir(d): checkout(c, d + "/final", c["final"]); checkout(c, d + "/before", {**c["frozen"], **{p: s for p, s in c["final"].items() if is_test(p)}})
    after, before = pytest(c, d + "/final"), pytest(c, d + "/before")
    if None in (after, before): return "the test takes longer than two minutes here"
    if not after: return "the later test does not pass here on the rebuilt files"
    if before: return "the test already passes at the interruption"


def pattern(p):
    drive, rest = re.match(r"([A-Za-z]:|)/?(.*)", p).groups()
    first = rf"{drive}(\\+|/)" if drive else r"(\\+|/)"
    return re.compile((r"(?i)(?<![\w.])" + first + r"(?:\\+|/)".join(map(re.escape, rest.split("/"))) + r"(?![\w.-])").encode())


def build(c, d, arm, files, spec, note):
    """Make one run folder: repository, cut transcripts, memory as it was, and the prompt."""
    base = c["root"] if c["cwd"].lower().startswith(c["root"].lower()) else c["cwd"]
    inside = c["root"][len(base):] if c["root"].lower().startswith(base.lower()) else "/repo"
    slug = os.path.basename(os.path.dirname(c["file"])); sid = Path(c["file"]).stem; hist = f"{d}/hist/projects/{slug}"
    swaps = [(pattern(os.path.dirname(c["file"])), hist), (pattern(CLAUDE + "/plans"), d + "/plans"), (pattern(c["root"]), d + "/work" + inside), (pattern(base), d + "/work")]
    def rw(b):
        for p, to in swaps: b = p.sub(lambda m: to.replace("/", m[1].decode()).encode(), b)
        return b
    hide = not spec
    checkout(c, d + "/work" + inside, {p: rw(s.encode()).decode() for p, s in {**c["frozen"], **({p: s for p, s in c["final"].items() if is_test(p)} if hide else {})}.items()})
    os.makedirs(hist); after = []
    for f in glob.glob(os.path.dirname(c["file"]) + "/*.jsonl"):
        with open(f, "rb") as src, open(f"{hist}/{os.path.basename(f)}", "wb") as dst:
            main = Path(f).stem == sid
            for n, line in enumerate(src):
                if main and n == c["line"]: after = [json.loads(rw(x)) for _, x in zip(range(30), src)]; break
                m = re.search(rb'"timestamp":"([^"]+)"', line)
                if m and m[1].decode() > c["t"]:
                    if main: continue
                    break
                dst.write(rw(line))
    mem = {}; home = os.path.dirname(c["file"]).lower() + "/memory/"
    for e in files:
        if e[1].lower().startswith(home) and e[0] <= c["t"]: mem[e[1][len(home):]] = step(mem.get(e[1][len(home):]), e)[0] or mem.get(e[1][len(home):])
    os.makedirs(d + "/mem")
    for p, s in mem.items():
        if s: put(f"{d}/mem/{p}", rw(s.encode()).decode())
    say = lambda s: parts.append(f"<system-reminder>\n{s}\n</system-reminder>"); parts = []
    for x in after:                                          # what Claude Code itself restored, in its own order
        a = x.get("attachment") or {}; k = a.get("type")
        if x.get("type") == "assistant": break
        if x.get("isCompactSummary"): parts.append(text(x["message"]["content"]))
        elif k == "file" and (a["content"].get("file") or {}).get("content") is not None: say(f"Read tool result for {a['filename']}:\n{a['content']['file']['content']}")
        elif k == "compact_file_reference": say(f"{a['filename']} was read before the summary but is too large to include. Use Read if you need it.")
        elif k == "plan_file_reference": put(a["planFilePath"].replace("\\", "/"), a["planContent"]); say(f"A plan file exists at {a['planFilePath']}:\n\n{a['planContent']}")
        elif k == "invoked_skills": say("Skills invoked in this session:\n\n" + "\n\n---\n\n".join(s["name"] + "\n\n" + s["content"] for s in a["skills"]))
    server = {}
    if arm == "B":
        server = dict(PYTHONPATH=SRC, CLAUDE_PATH=d + "/hist", AGENT_HISTORY_HOME=d + "/index", AGENT_HISTORY_GRAPH_DB=d + "/index/index.sqlite", AGENT_HISTORY_SOURCES="claude",
                      **{k: d + "/none" for k in ("CODEX_PATH", "GEMINI_PATH", "CURSOR_PATH", "OPENCODE_DB")})
        tool = lambda *a, **j: subprocess.run([sys.executable, "-X", "utf8", "-m", "agent_history_mcp", *a], env=clean_env(**server), input=json.dumps(j).encode(), capture_output=True, check=True).stdout
        j = dict(session_id=sid, transcript_path=f"{hist}/{sid}.jsonl", cwd=d + "/work")
        tool("refresh"); tool("hook", "pre-compact", **j, hook_event_name="PreCompact", trigger="auto")
        o = tool("hook", "session-start", **j, hook_event_name="SessionStart", source="compact")
        if o.strip(): say("SessionStart hook additional context: " + json.loads(o)["hookSpecificOutput"]["additionalContext"])
    if arm == "C": say("Handoff note written by the previous agent just before the interruption:\n\n" + rw(note.encode()).decode())
    spec = spec or f"Finish the work that was in progress. The last request was: {c['ask']!r}. It is done when these test files pass, unchanged: {', '.join(c['tests'])}"
    put(d + "/prompt.txt", "\n\n".join(parts) + f"\n\nThis is an offline copy of the project at the moment of the interruption: no network, no deploys. The only piece of work to do now:\n\n{spec}\n\n"
        f"The only shell commands allowed are `python -m pytest ...` and read-only git written as `git -C {d}/work{inside} show|log|diff|status ...`; use Read, Grep, Glob, Edit and Write for the rest. "
        f"Change the source code, then check it with `python -m pytest` from {d}/work{inside}. Stop when it is done.")
    put(d + "/mcp.json", json.dumps({"mcpServers": {"agent-history": {"command": sys.executable, "args": ["-X", "utf8", "-m", "agent_history_mcp"], "env": server}} if arm == "B" else {}}))
    deny = ["//" + re.sub(r"^([A-Za-z]):", lambda m: m[1].lower(), p).lstrip("/") + "/**" for p in (c["root"], CLAUDE, os.path.dirname(d) + "/check")]
    put(d + "/settings.json", json.dumps({"autoMemoryDirectory": d + "/mem", "permissions": {"deny": [f"{k}({p})" for p in deny for k in ("Read", "Edit")]}}))


def claude(d, cwd, prompt, model, budget, *args):
    t = time.time(); out = d + "/out.jsonl"
    with open(out, "wb") as o, open(d + "/err.txt", "wb") as e:
        p = subprocess.Popen(["claude", "-p", "--model", model, "--output-format", "stream-json", "--verbose", "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "project",
                              "--disable-slash-commands", "--max-budget-usd", str(budget), *args], cwd=cwd, env=clean_env(), stdin=subprocess.PIPE, stdout=o, stderr=e)
        try: p.communicate(prompt.encode(), timeout=1200)
        except subprocess.TimeoutExpired: p.kill()
    end = next((x for x in map(json.loads, filter(str.strip, open(out, encoding="utf-8"))) if x.get("type") == "result"), {})
    u = {k: sum(v.get(k, 0) for v in (end.get("modelUsage") or {}).values()) for k in USAGE}
    return {**u, "total": sum(u[k] for k in USAGE[:4]), "turns": end.get("num_turns"), "seconds": round(time.time() - t, 1), "end": end.get("subtype") or "time limit"}, end.get("result") or ""


def write_note(c, out, model, budget):
    d = f"{out}/{c['id']}/note"
    if not os.path.exists(d + "/note.md"):
        lines = open(c["file"], encoding="utf-8").read().split("\n")[:c["line"]]; o = []
        for l in lines[max((n for n, l in enumerate(lines) if '"subtype":"compact_boundary"' in l), default=0):]:
            try: x = json.loads(l)
            except ValueError: continue
            if x.get("type") not in ("user", "assistant") or x.get("isSidechain"): continue
            m = x["message"]["content"]
            for b in [{"type": "text", "text": m}] if isinstance(m, str) else m:
                if b.get("type") == "text": o.append(f"[{x['type']}] {b['text']}")
                elif b.get("type") == "tool_use": o.append(f"[tool call {b['name']}] {json.dumps(b['input'], ensure_ascii=False)[:1500]}")
                elif b.get("type") == "tool_result": o.append("[tool result] " + text(b.get("content"))[:2500])
        os.makedirs(d, exist_ok=True)
        r, note = claude(d, d, "Below is your own working session so far. It is about to be interrupted, and another agent with none of this context will take over. Write a one-page handoff note for it, at most 500 words: "
                         "the goal, what is done, what is half done and exactly where, decisions and why, exact names, values and file paths it will need, traps, and the next steps in order. Reply with the note only.\n\n<session>\n"
                         + "\n".join(o)[-600000:] + "\n</session>", model, budget, "--tools", "")
        put(d + "/note.md", note); put(d + "/result.json", json.dumps(r))
    return open(d + "/note.md", encoding="utf-8").read(), json.load(open(d + "/result.json"))


def run(c, arm, rep, o, files, specs, notes):
    d = f"{o.out}/{c['id']}/{arm}{rep}"
    if not os.path.exists(d + "/result.json"):
        if os.path.exists(d): raise SystemExit(f"{d} is half finished; remove it and start again")
        spec = specs.get(str(c["id"])); build(c, d, arm, files, spec, notes[c["id"]][0])
        names = ("session_recall", "search_history", "handoff_brief", "get_session", "list_sessions", "search_graph")
        r, _ = claude(d, d + "/work", open(d + "/prompt.txt", encoding="utf-8").read(), o.model, o.budget, "--settings", d + "/settings.json", "--mcp-config", d + "/mcp.json", "--permission-mode", "acceptEdits",
                      "--add-dir", d + "/hist", d + "/mem", *([d + "/plans"] if os.path.isdir(d + "/plans") else []), "--tools", "Read,Grep,Glob,Edit,Write,Bash,ToolSearch", "--allowedTools", "Read", "Grep", "Glob", "Edit", "Write",
                      "Bash(python -m pytest *)", "Bash(cd * && python -m pytest *)", *[f"Bash(git -C * {g} *)" for g in ("show", "log", "diff", "status")], *(["mcp__agent-history__" + n for n in names] if arm == "B" else []))
        work = next(p for p in (d + "/work" + c["root"][len(c["cwd"]):], d + "/work/repo", d + "/work") if os.path.isdir(p + "/.git"))
        for p, s in c["final"].items():
            if is_test(p): put(f"{work}/{p}", s)             # judged with a clean copy of the later tests
        put(d + "/result.json", json.dumps({"case": c["id"], "arm": arm, "rep": rep, **r, "pass": bool(pytest(c, work))}))
    r = json.load(open(d + "/result.json")); print(f"case {r['case']} {arm}{rep}: {'pass' if r['pass'] else 'FAIL'}, {r['total']:,} tokens, {r['turns']} turns, {r['seconds']} s, ${r['costUSD']:.2f}", flush=True); return r


def summary(R, notes):
    """Per case, tokens of B and C against A. The interval is over cases, because repeats of one case are not new evidence."""
    print("\n(C includes the tokens spent writing the note, once per run)")
    for arm in "BC":
        x = []
        for i in sorted({r["case"] for r in R}):
            mean = lambda a: statistics.mean(r["total"] + (notes[i][1]["total"] if a == "C" else 0) for r in R if r["case"] == i and r["arm"] == a)
            x.append(math.log(mean(arm) / mean("A")))
        fails = lambda a: sum(not r["pass"] for r in R if r["arm"] == a)
        line = f"{arm} against A: {100 * (math.exp(statistics.mean(x)) - 1):+.0f}% tokens over {len(x)} cases"
        if len(x) > 1:
            h = T95.get(len(x), 2.1) * statistics.stdev(x) / math.sqrt(len(x)); m = statistics.mean(x)
            line += f" (95% range {100 * (math.exp(m - h) - 1):+.0f}% to {100 * (math.exp(m + h) - 1):+.0f}%)"
        print(line + f"; failed runs {fails(arm)} against {fails('A')}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--run", action="store_true"); a.add_argument("--repeats", type=int, default=2); a.add_argument("--max-cases", type=int, default=10)
    a.add_argument("--project", default="", help="only logs whose folder name contains this"); a.add_argument("--specs"); a.add_argument("--model", default="claude-sonnet-5-6")
    a.add_argument("--budget", type=float, default=4); a.add_argument("--jobs", type=int, default=3); a.add_argument("--out", default="replay-runs")
    o = a.parse_args(); o.out = os.path.abspath(o.out).replace("\\", "/")
    logs = sorted(glob.glob(CLAUDE + "/projects/*/*.jsonl"), key=os.path.getsize, reverse=True); total = 0; cases = []; files = []
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as ex:
        for n, cs, fs in ex.map(scan, logs):
            files += fs
            if o.project in (cs[0]["file"] if cs else ""): total += n; cases += cs
    files.sort(key=lambda e: e[0]); dropped = collections.Counter(); good = []
    print(f"{total} compactions; {len(cases)} followed, in the same request, by more edits and a passing pytest run")
    for c in sorted(cases, key=lambda c: c["t"]):
        c["id"] = f"{Path(c['file']).stem[:8]}-{c['line']}"; why = rebuild(c, files)
        if why: dropped[why.split(":")[0]] += 1
        else: good.append(c)
    with ThreadPoolExecutor(4) as ex:
        for c, why in zip(list(good), ex.map(lambda c: verify(c, o.out), good)):
            if why: dropped[why] += 1; good.remove(c)
    for why, n in dropped.most_common(): print(f"  dropped {n}: {why}")
    print(f"usable cases: {len(good)}, from {len({c['file'] for c in good})} session(s)")
    for c in good: print(f"  {c['id']}  {c['t'][:16]}  {os.path.basename(c['root'])}  {', '.join(c['tests'])}")
    good = random.Random(1).sample(good, min(len(good), o.max_cases)); n = len(good) * 3 * o.repeats
    print(f"A replay would be {n} runs and {len(good)} notes, at most ${o.budget * (n + len(good)):.0f}." + ("" if o.run else " Add --run to start it."))
    if not o.run or not good: return
    specs = json.load(open(o.specs, encoding="utf-8")) if o.specs else {}
    with ThreadPoolExecutor(o.jobs) as ex:
        notes = dict(zip([c["id"] for c in good], ex.map(lambda c: write_note(c, o.out, o.model, o.budget), good)))
        todo = [(c, arm, rep) for c in good for arm in "ABC" for rep in range(o.repeats)]; random.Random(2).shuffle(todo)
        summary(list(ex.map(lambda x: run(*x, o, files, specs, notes), todo)), notes)


if __name__ == "__main__":
    main()
