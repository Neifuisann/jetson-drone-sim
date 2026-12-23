# AGENTS.md

For any coding agent that loads this file. It only points at the real notes, so it does not go stale. (Until 2026-12-23 it was an older copy of CLAUDE.md.)

1. Read [CLAUDE.md](CLAUDE.md) first: what the project is, where code runs, everyday commands and the rules (sudo needs a password, never `pkill -f` your
   own pattern, fixed-length recordings only, no flight-controller parameter changes unless asked, commit only when asked, the repo is public).
2. Then [docs/README.md](docs/README.md) for the topic doc of the task, [docs/flights.md](docs/flights.md) for the flights and their logs, and
   [docs/gotchas.md](docs/gotchas.md) before running anything on the Jetson.
3. Skills are in `.agents/skills/`, copies of `.claude/skills/`: change the `.claude` one, then copy it.
