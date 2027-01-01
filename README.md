# agent-history-mcp

Local memory, handoff, analytics and skill mining across your coding agents.

`agent-history-mcp` is a local MCP server and CLI that reads the session history of **Claude Code**, **OpenAI Codex CLI**, **Gemini CLI**, **OpenCode** and **Cursor**. It indexes everything into one local SQLite database, then lets any of those agents:

- **search** what was solved before, in any agent
- **pick up where another agent stopped** in the same repository (handoff briefs and checkpoints)
- **survive context compaction** in Claude Code and Codex: checkpoint the session before it compacts, put the checkpoint back after, and recall the exact text the summary dropped
- **keep instructions in sync** across CLAUDE.md, AGENTS.md, GEMINI.md and auto-memory
- **analyze sessions** for time, tokens, failing commands and friction
- **turn repeated workflows into skills**: mine, draft a `SKILL.md`, install it for every agent, then track whether it is actually used

Everything runs locally and deterministically. There are no network calls, no model calls, and no API keys. History files are read-only. The only writes outside `~/.agent-history-mcp` happen when you pass `apply=true`.

## Why

Claude Code, Codex, Gemini CLI, Cursor and OpenCode all keep their own transcripts, memories and instruction files, and none of them reads the others'. If you switch tools mid-task, the next agent starts cold. Fixes you made with one agent get rediscovered by another. Workflows you repeat every week never become reusable skills. Each tool now speaks the open [Agent Skills](https://agentskills.io) format and MCP, so one local layer can bridge all of them.

## Quick start

```bash
pip install git+https://github.com/monishkumarvr/agent-history-mcp.git
```

If the `agent-history` and `agent-history-mcp` launchers don't end up on your PATH (this happens on Windows), use `python -m agent_history_mcp` in their place everywhere below, for example `python -m agent_history_mcp hook pre-compact`. Use the full path to `python.exe` in agent configs.

**Claude Code** (`~/.claude/.mcp.json` or `claude mcp add agent-history -- agent-history-mcp`):

```json
{
  "mcpServers": {
    "agent-history": { "command": "agent-history-mcp" }
  }
}
```

**Codex CLI** (`~/.codex/config.toml`):

```toml
[mcp_servers.agent-history]
command = "agent-history-mcp"
```

**Gemini CLI** (`~/.gemini/settings.json`), **Cursor** (`~/.cursor/mcp.json`) and **OpenCode** all accept the same command in their MCP server settings.

Then ask any agent:

```text
Where did the last agent stop in this repo?            -> handoff_brief
Did I solve a similar Redis timeout before?            -> search_history
What did I spend this week on, and where did I struggle? -> analyze_sessions / history_report
Which of my workflows should become skills?            -> suggest_skills -> draft_skill -> install_skill
Are my skills actually being used?                     -> skill_health
Which rules does Codex know that Claude doesn't?       -> list_agent_memory -> sync_memory
What exactly did I ask before the last compaction?    -> session_recall
```

Clients that support MCP prompts expose `/handoff`, `/draft-skill` and `/weekly-review` as slash commands.

## Tools

| Area | Tool | What it does |
|------|------|--------------|
| Search | `search_history` | Word search over messages and command output, across every agent. A session needs only some of the words; rare words count most. A match in command output is shown with the result. Falls back to fuzzy matching when no word is found. Optional `project` filter. |
| | `list_sessions`, `get_session` | Browse sessions; `include_tools=true` interleaves commands, edits and errors. |
| Context bridge | `handoff_brief` | Where the latest sessions in a repo stopped: goal, open todos, files touched, command outcomes, unresolved errors, dead ends, latest checkpoint, live git state. |
| | `session_recall` | Exact text from one Claude or Codex session, including what context compaction summarized away: search it with `query`, or read one item in full: message `[mN]` with `message=N`, tool output `[eN]` with `event=N`. |
| | `save_checkpoint` | Save a note plus the brief for the next agent; `apply=true` also writes `.agent-context/HANDOFF.md`. |
| | `list_agent_memory` | Which instruction and memory files each agent reads, and the rules some agents are missing (drift). |
| | `suggest_rules` | Mines repeated corrections ("no, use pnpm"), stated preferences and rejected tool calls into rule candidates. |
| | `sync_memory` | Previews, then with `apply=true` writes, shared rules into a managed block in CLAUDE.md / AGENTS.md / GEMINI.md. |
| Analytics | `analyze_sessions` | Active time, tokens, tool mix, top and failing commands, edited files, friction, cross-agent comparison. |
| | `history_report` | Writes the same as a self-contained HTML report. |
| Scorecards | `score_sessions` | Scores each session on prompt clarity, context efficiency, rework, consistency and completion; lists the lowest and highest scorers. |
| | `get_session_scorecard` | Explains one session's scores, findings and remedies. |
| | `compare_sessions` | Compares two scorecards to see whether a workflow improved. |
| | `find_friction_patterns` | Friction that recurs across sessions: repeated file reads, failing commands, correction loops, vague openers, tool-call explosions. |
| | `suggest_instruction_updates` | Candidate CLAUDE.md / AGENTS.md rules derived from that friction, with session evidence. Read-only. |
| Skills | `suggest_skills` | Repeated multi-step workflows, checked against installed skills (create / update / skip). |
| | `draft_skill` | Deterministic Agent Skills `SKILL.md` with real example commands, failure modes and evidence. |
| | `install_skill` | Installs to `~/.claude/skills` and `~/.agents/skills` (or project scope). Dry run unless `apply=true`; never overwrites unless `overwrite=true`. |
| | `skill_health` | Per-agent usage, missed triggers, outcome proxies and drift for installed skills, with a keep / revise / update / retire call. |
| Index | `refresh_history_index` | Incremental refresh or full re-read into the index, with per-source counts and notes. |

## CLI

The `agent-history` command exposes the same features:

```bash
agent-history search "redis timeout" --project .   # search past sessions
agent-history sessions --source codex -n 10  # list recent sessions
agent-history handoff --project .            # brief for this repo
agent-history switch "fleet rollout"         # pick a past session, open a new chat from it (Claude, Codex, OpenCode, Antigravity)
agent-history checkpoint "Paused: waiting on API keys"
agent-history analyze --days-back 7 --group-by source
agent-history report                         # HTML report path
agent-history token-report --days-back 0      # cache hits, idle re-writes, compactions, re-sent output
agent-history skills suggest
agent-history skills draft wf-1a2b3c4d5e6f > SKILL.md
agent-history skills install --file SKILL.md --apply
agent-history skills health
agent-history memory                         # instruction files and drift
agent-history rules --min-sessions 2
agent-history sync-memory                    # dry-run diff
agent-history hook pre-compact               # PreCompact hook (--source codex for Codex)
agent-history hook session-start             # SessionStart hook: handoff, or the checkpoint after compaction
agent-history hook pre-tool-use              # PreToolUse hook (matcher Read): log, or block, re-reads of unchanged files
agent-history reread-guard                   # its mode and what it has counted (observe / on / off to switch)
agent-history refresh                        # update the index now (--rebuild to read everything again)
agent-history                                # runs the MCP server
```

### Automatic handoff in Claude Code

To start every Claude Code session with what other agents last did in the repo, add a SessionStart hook to `~/.claude/settings.json`:

```json
{
  "hooks": {
    "SessionStart": [
      { "hooks": [{ "type": "command", "command": "agent-history hook session-start" }] }
    ]
  }
}
```

The hook prints nothing when there is no other-agent history for the directory. For Codex, Gemini CLI, Cursor or OpenCode, add one line to AGENTS.md or GEMINI.md: *"At the start of a task, call the agent-history `handoff_brief` tool for this repository."*

### Compaction without losing context

Compaction swaps a long conversation for a short summary. On real history it kept a median 12% of tokens in Claude Code and 23% in Codex, and Claude re-read thousands of files it had read before compacting. The transcript on disk still has everything, so two hooks and one tool bring it back:

1. `hook pre-compact` builds a checkpoint from the transcript just before compaction (no model call; about 2 s on a 113 MB session). It holds only what native summaries tend to lose: open todos, commands that failed and were not fixed, and a pointer to `session_recall`. It is always under 2,000 characters.
2. `hook session-start` sees `"source": "compact"` and puts that checkpoint back into context.
3. The checkpoint tells the agent to call `session_recall` for anything it still needs word for word.

For Claude Code, add both hooks to `~/.claude/settings.json` (the SessionStart entry also covers the handoff above):

```json
{
  "hooks": {
    "PreCompact": [
      { "hooks": [{ "type": "command", "command": "agent-history hook pre-compact", "timeout": 120 }] }
    ],
    "SessionStart": [
      { "hooks": [{ "type": "command", "command": "agent-history hook session-start" }] }
    ]
  }
}
```

A `# Compact instructions` section in CLAUDE.md also steers what the summary keeps.

Codex (0.150 and later) has the same two events, with the same input and output, in `~/.codex/hooks.json`. Approve the new hooks once with `/hooks`:

```json
{
  "hooks": {
    "PreCompact": [
      { "hooks": [{ "type": "command", "command": "agent-history hook pre-compact --source codex", "timeout": 120 }] }
    ],
    "SessionStart": [
      { "matcher": "compact", "hooks": [{ "type": "command", "command": "agent-history hook session-start --source codex" }] }
    ]
  }
}
```

`compact_prompt` in `~/.codex/config.toml` steers what the Codex summary keeps.

### Re-reads of unchanged files (Claude Code, experimental)

On real history about 6% of Claude's `Read` calls in the main conversation repeated the exact same range of a file, with no edit or compaction in between (22% repeated the path, mostly to read a different range). Each copy stays in context and is re-sent on every later call. `hook pre-tool-use` remembers each Read (path, line range, file mtime and size) and has three modes:

- `observe` (default): never blocks. It logs each Read as allowed or "would be blocked" to `~/.agent-history-mcp/reread-guard.jsonl` (time, session id, file size; no paths or contents), so you can see what blocking would save first.
- `on`: denies a repeat of the same range of an unchanged file, saying when it was read. Repeating the Read lets it through, for when the earlier output is really gone from context.
- `off`: does nothing.

A subagent keeps its own list, and `hook pre-compact` clears the list, since compaction drops the earlier reads. The log is kept.

```json
{
  "hooks": {
    "PreToolUse": [
      { "matcher": "Read", "hooks": [{ "type": "command", "command": "agent-history hook pre-tool-use" }] }
    ]
  }
}
```

It adds about 0.3 s per Read. `agent-history reread-guard observe|on|off` switches mode from the next Read, without editing settings, and `agent-history reread-guard` prints the mode and the counts so far. Codex reads files through shell commands, so there is no Codex version.

## Supported sources

| Agent | Default location | Format | Notes |
|-------|------------------|--------|-------|
| Claude Code | `~/.claude/projects/` | JSONL | Tool calls/results, cwd, branch, model, tokens. Subagent transcripts are merged into their parent. |
| Codex CLI | `~/.codex/sessions/`, `~/.codex/archived_sessions/` | JSONL rollouts | Function/custom/local-shell calls, exit codes, token counts, thread names. |
| Gemini CLI | `~/.gemini/tmp/<project>/chats/` | JSONL replay log (legacy JSON) | Messages, tool calls, tokens. |
| OpenCode | `~/.local/share/opencode/opencode*.db` | SQLite, read-only | Messages, tool parts, tokens. |
| Cursor | `<Cursor User dir>/globalStorage/state.vscdb` | SQLite key-value, read-only | Agent/composer chats, tool calls, workspace folder. Undocumented format; best effort. The cursor-agent CLI store is detected but not parsed yet. |

Override locations with environment variables, and limit sources with `AGENT_HISTORY_SOURCES` (e.g. `claude,codex`):

```json
{
  "mcpServers": {
    "agent-history": {
      "command": "agent-history-mcp",
      "env": {
        "CLAUDE_PATH": "/custom/.claude",
        "CODEX_PATH": "/custom/.codex",
        "GEMINI_PATH": "/custom/.gemini",
        "OPENCODE_DB": "/custom/opencode",
        "CURSOR_PATH": "/custom/Cursor/User",
        "AGENT_HISTORY_HOME": "/custom/agent-history-data",
        "AGENT_HISTORY_GRAPH_DB": "/custom/history_graph.sqlite"
      }
    }
  }
}
```

Derived data (index, checkpoints, compaction checkpoints, reports) lives in `~/.agent-history-mcp/` unless `AGENT_HISTORY_HOME` is set.

## How it works

```text
source adapters (claude, codex, gemini, opencode, cursor)
    -> one event model: messages, tool calls/results, commands, paths, exit codes,
       todos, skills, user signals (corrections, interrupts, rejections), cwd, tokens
    -> incremental SQLite index (unchanged units are skipped by change token)
       sessions · messages · events · word index · installed_skills
    -> search · handoff · memory sync · analytics · workflow mining · skill health
```

- **Search** answers from the last finished index, so it does not wait for a refresh. A background process adds anything newer. Messages from the last minute or so can be missing, and the output says how old the index is.
- **Workflow mining** turns each session into an action skeleton: shell commands normalized to `git commit`, `npm run build` and so on, edits by file type, MCP calls and skills, with read-only noise removed. It counts contiguous step sequences shared across sessions, drops patterns that appear almost everywhere, and keeps only the longest pattern that covers a given set of sessions. Patterns seen in several projects are marked `global`.
- **Skill overlap** compares a candidate's key terms with installed skills' names, descriptions and bodies, so you update an existing skill instead of adding a near-duplicate.
- **Skill health** detects use through the Skill tool, `/slash-commands` and reads of `…/skills/<name>/SKILL.md`. It finds missed triggers by matching the installed workflow's steps, or the skill's name, against later sessions.
- **Compaction checkpoints** are built from the transcript, not by a model, in about 2 s for a 100 MB session. `session_recall` reads the transcript file directly, so it also sees the session that is still running.
- **Handoff** summarizes events. It does not summarize with a model, so a brief costs a few hundred tokens and is reproducible.
- **Command outcomes in a brief** are `ok`, `FAILED`, `not finished` (blocked, refused or interrupted) or `exit 1, no error shown`. Exit code 1 counts as a failure only when the output has a line that reads like an error, because `grep` and others also return 1 for "nothing found". The error shown is the last such line. An error stays listed until the same kind of command succeeds later.
- **Memory sync** only edits the text between `<!-- agent-history:begin -->` and `<!-- agent-history:end -->`.

The index is rebuilt automatically when its schema version changes. You can also run `refresh_history_index(rebuild=true)` to read every transcript again. A session stays in the index after its transcript is deleted, and a rebuild keeps it too. A schema version change does not, so keep a copy of the index if those sessions matter to you. After upgrading, restart your agents: a server that is already running keeps the old code.

Versions before January 2027 also built a knowledge graph in the index, which took up most of the file. Nothing reads it now. After every agent has been restarted, run `agent-history compact` once to drop it and give the unused space back to the disk. Sessions are not touched. It needs free disk space of up to about twice the size of the data that stays.

## Security and privacy

- History is read-only. Agent transcripts and databases are never modified; SQLite stores are opened in read-only mode.
- There are no network or model calls.
- Every tool output passes through secret redaction: API keys, GitHub, Slack and AWS tokens, JWTs, bearer tokens, private keys, labelled passwords (`password=`, `DB_PASSWORD=`, `sshpass -p`), URL credentials and pasted logins shaped like `word@1234`. Set `AGENT_HISTORY_REDACT=0` to disable it.
- Redaction works by pattern, so a password with no label and an unusual shape can still get through. It can also hide harmless code such as `secret = some_function(`.
- Writes are opt-in. `install_skill`, `sync_memory` and `save_checkpoint(apply=true)` show a dry run or diff first and write only with `apply=true`. Project-scope writes land in your repository, so review them before committing.
- Credentials files such as `~/.codex/auth.json` are never read.
- Redaction applies to what the tools show. The index on disk can still hold unmasked secrets from your messages, including from transcripts you have deleted since, so treat `~/.agent-history-mcp/` like your history directories. To erase everything, delete the index file there.

## Limitations

- The Cursor and OpenCode formats are undocumented or change between versions. Their parsers degrade to skipping, with a note in `refresh_history_index`.
- Skill candidates and rule candidates come from fixed rules, not a model. Treat them as suggestions to review.
- Cross-agent comparisons and skill outcome numbers are directional, not controlled experiments.
- Session scorecards are rule-based heuristics, not a measure of final code quality.
- The first index build over a large history can take a while. Later refreshes only parse changed units.
- `search_history` covers the first 8,000 characters of each command output, and not the commands themselves: adding them made results worse. The first refresh after upgrading reads every session again to add the output; searches keep answering from the old index meanwhile.
- `session_recall` searches messages, commands and full tool outputs, but not the file text an agent passed to a write or edit tool. It re-reads the transcript on every call.
- Compaction checkpoints need the agent's hooks: Claude Code, or Codex 0.150 and later. Gemini CLI, Cursor and OpenCode are not covered.
- Briefs recognise errors with a word list, so an unusual message can be missed; that command then shows as `exit 1, no error shown`. A failure fixed by running a different command stays listed as unresolved.

See [docs/ROADMAP.md](docs/ROADMAP.md) for the landscape research and planned work.

## Benchmarks

Measured on one Windows laptop against its own history (579 sessions, 7.2 GB index). Treat these as a guide, not a general claim. Search times are for a server that is already running; the first search after a start can take about a second.

| `search_history` | Before December 2026 | Messages only |
|---|---|---|
| Right session in the first five (160 searches with a known answer) | 21.2% | 70.6% |
| Same, with a `project` filter | 49.4% | 82.5% |
| Time per search | 3.3–4.8 s (3 runs) | 0.08 s median, 0.18 s slowest (20 runs) |

Mixing graph results into the new word search lowered the first figure from 70.6% to 60.0%, so the graph, and the `search_graph` tool built on it, were removed in January 2027.

`search_history` now also searches command output. Compared on a smaller index of 173 sessions, with 86 new questions written and fixed before either version was asked:

| `search_history` | Messages only | With command output |
|---|---|---|
| Right session in the first five | 47 of 86 | 62 of 86 |
| Same, questions about command output | 21 of 45 | 34 of 45 |
| Same, questions about chat | 26 of 41 | 28 of 41 |
| Time per search, median | 0.18 s | 0.20 s |
| Index size | 1.21 GB | 1.37 GB |

On the full history (about 560 sessions competing, 83 of the questions), the right session was in the first five 44 times with messages only and 57 times with command output. A search took 0.23 s and 0.24 s. Adding the output to that 7.2 GB index took 9 minutes, once, with up to 2.9 GB of memory.

Two scripts let you measure on your own history:

```bash
python benchmarks/benchmark_retrieval.py    # indexing, refresh and query times
python benchmarks/replay_handoff.py         # finds interrupted work that could test handoffs (free)
```

`replay_handoff.py --run` replays those cases with `claude -p`. That calls a model and costs money. `--budget` caps each run, not the total; the free command prints the most a full replay could cost.

## Development

```bash
pip install -e .
python -m unittest discover -s tests
python -m py_compile src/agent_history_mcp/*.py src/agent_history_mcp/sources/*.py tests/*.py
python benchmarks/benchmark_retrieval.py
```

`tests/fixtures.py` writes realistic synthetic histories for all five agents. New features should be tested against more than one source.

## File structure

```text
src/agent_history_mcp/
  server.py        MCP tools and prompts
  cli.py           agent-history CLI and hooks
  model.py         unified session/event model, canonical tools, command signatures
  sources/         claude, codex, gemini, opencode, cursor adapters
  graph.py         incremental SQLite index
  search.py        FTS5 + fuzzy keyword search and formatting
  parsers.py       older Codex/Claude parser names, kept for compatibility
  handoff.py       handoff briefs and checkpoints
  switch.py        pick a past session and open a new chat from it
  compaction.py    pre-compaction checkpoints and session_recall
  reread.py        re-read guard: observe, block or off
  memory_sync.py   instruction/memory discovery, drift, rule mining, managed-block sync
  analytics.py     session analytics and HTML report
  tokens.py        token report: cache hits, idle re-writes, compactions
  analysis.py      per-session scorecards and instruction suggestions
  workflows.py     workflow pattern mining
  skills.py        skill candidates, overlap, SKILL.md drafts, skill health
  skill_store.py   installed-skill discovery, usage detection, installation
  redact.py        secret redaction
tests/             unittest suites + multi-agent fixtures
benchmarks/        retrieval benchmark and handoff replay
docs/ROADMAP.md    research notes and next steps
```

## License

MIT
