# GEMINI.md

Antigravity (IDE and `agy` CLI) loads this file automatically; it does not load CLAUDE.md.
This file only points at the real notes, so nothing here goes stale. (Until 2026-12-03 it held a
17 KB copy of .agent/rules from 2026-11-24; that copy is in git history.)

1. Read [CLAUDE.md](CLAUDE.md) first: where code runs, common commands, and the rules
   (sudo needs a password, never `pkill -f` your own pattern, fixed-length recordings only,
   don't change flight-controller parameters unless asked, commit only when asked).
2. Then [docs/README.md](docs/README.md) for the topic doc of the task, and
   [docs/gotchas.md](docs/gotchas.md) before running anything on the Jetson.
3. How the user wants answers: [.agent/rules/01-working-with-user.md](.agent/rules/01-working-with-user.md)
   (short, a number and a unit for every claim, say what was not verified).

You are often called by Claude Code through `scripts/gemini.sh` as a helper
([docs/gemini-colab.md](docs/gemini-colab.md)). In that case:
- Answer the task only, as plain text. Claude reads your answer and checks it; the user may not see it.
- Quote file paths with line numbers for every claim about code, so it can be checked fast.
- In read-only mode, do not write plans or ask for approval: just answer.
- Never touch the hardware (no ssh to the Jetson or Pi, no serial port to a flight controller),
  never push, never commit.
