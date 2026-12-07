# Gemini and Colab alongside Claude

Set up 2026-12-03. Google AI Pro gives two things Claude Code can call from the laptop:

| Tool | What | Installed | Auth |
|---|---|---|---|
| `agy` 1.5.11 (Antigravity CLI) | Gemini agent, headless with `-p` | `~/.local/bin/agy` (came with Antigravity) | already signed in |
| `colab` 0.8.0 (google-colab-cli) | Colab VMs with T4 / L4 / G4 / A100 / H100 GPUs | `~/.local/colab-lib` + wrapper `~/.local/bin/colab` | signed in (2026-12-04, `2500.00` compute units; check allocation with `python3 rl/colab_run.py --check`) |

The point: Claude's weekly quota is the scarce one. Work that is mostly reading or drafting goes to
Gemini on Google's quota; GPU work goes to Colab instead of Kaggle. Claude stays the one that
decides, edits shared files and talks to the hardware.

## Gemini: who does what

| Give to Gemini (`scripts/gemini.sh`) | Keep in Claude |
|---|---|
| Read many files / a long journal / a big log and answer one question | Edits to the repo the user will commit |
| "Where is X done", call graphs, list every use of a param | Anything over ssh to the Jetson / Pi, serial to an FC |
| Web lookups: datasheets, PX4/ArduPilot param meaning, library versions | Flight-safety decisions, param changes |
| First drafts of docs, journal sections, usage blocks | Final wording the user reads |
| Second-opinion review of a diff (`git diff \| scripts/gemini.sh -`) | Acting on that review |
| Boilerplate in a separate git worktree (`--write`) | Merging it |

Rules for Claude when delegating:
- Give Gemini a self-contained prompt with file paths; ask for paths + line numbers for every claim.
- Check anything Gemini says before acting on it or telling the user (it is a second model, not proof).
- Read-only is the default. `--write` only in a git worktree that Claude is not editing.
- One follow-up on the same topic: `--continue <conversation_id>` (printed on stderr) instead of a
  fresh prompt, so the files are not read again.
- Not for one-line questions: a call costs 25-50 s and 16-24 k Gemini tokens even for a tiny task
  (2026-12-03, four test calls). Worth it when Claude would read more than ~3 large files.

```bash
scripts/gemini.sh "Which scripts in real/jetson/ open the D430? Give file:line for each."
git diff | scripts/gemini.sh -
scripts/gemini.sh --model gemini-4-neon-high "..."     # harder reasoning, more quota
```

Models (`agy models`, 2026-12-03): Gemini 4 Neon / Carbon / Hydrogen in low..xhigh, plus
Claude Opus 5.5 and Sonnet 5.5 served through Google's quota. Default in the script:
`gemini-4-neon-medium`.

Quota: Pro is a "high" quota reset every 5 hours, with a weekly cap; the IDE, the CLI and headless
calls share it. Google publishes no numbers. Headless use of the unmodified `agy` binary on your own
account is allowed per Google forum replies (2026-11). Don't loop it.

Gemini loads `GEMINI.md` at the repo root (checked 2026-12-03: not CLAUDE.md, not AGENTS.md, not
`.agent/rules`). GEMINI.md now only points at CLAUDE.md and docs/, so it can't go stale.

Headless trap (2026-12-03): `agy -p` cannot ask for permission, so any shell command not on an
allow-list is silently denied and the reply comes back empty with status SUCCESS. The script
passes a read-only allow-list (grep, rg, ls, cat, head, tail, wc, git log/diff/show/status/grep)
via `--settings`, tells Gemini about it in the prompt, prints `denied ...` lines and exits 1 on an
empty answer. Test after the fix: D430 question, 3 of 3 file:line answers correct, 48 s.

Raw replies: `~/.cache/gemini_runs/*.json`. Antigravity's own state: `~/.gemini/antigravity-cli/`.

## Colab: GPU jobs

First time (needs a browser, user does it):
```bash
colab sessions
```
Then `colab usage` shows the compute-unit balance (`2500.00 compute units` on Pro/Ultra, checked 2026-12-04).

**Server status check (2026-12-04 22:50 +07):** OAuth and `colab usage` / `colab sessions` succeed (`0` active
assignments, `2500.00` units), but `POST https://colab.research.google.com/tun/m/assign` returned `HTTP 503 Service
Unavailable` (`{"outcome": 5}`) across `T4`, `L4`, `A100`, and CPU (matching the web UI block on this account). Probe
whether runtime assignment is healthy again without leaking compute units:
```bash
python3 rl/colab_run.py --check
```

Typical job: RL policy training ([rl-policy.md](rl-policy.md)) via `rl/colab_run.py` (uploads a tarball of `rl/`,
runs `train.py`, downloads `/content/rl_work/run`, and **always** calls `colab stop` in `finally:` so compute units
never leak; fall back to `rl/kaggle/build.py` + `kaggle kernels push` whenever Colab returns 503):
```bash
python3 rl/colab_run.py --gpu L4 --out rl/runs/2026-12-05/colab-px4 \
  --resume rl/runs/2026-11-23/rl-nav-t2/run/ckpt.pt \
  -- --steps 4e8 --n-envs 16384 --horizon 32 --minibatches 8 --fc-preset mixed --est-bias 0.9 --drift-hi 0.06 --eval-every 5e7
```
- Always `-s <name>`, always `colab stop` at the end: an idle VM still burns compute units.
- A wrong `--gpu` name silently becomes A100 (most expensive). Spell exactly: T4, L4, G4, A100, H100.
- `colab run --gpu T4 script.py` = new VM, run, delete VM. Not for `.ipynb`.
- No Docker on Colab. System packages via `colab ssh -s X -- apt-get -y install ...`.
- Detached jobs through `colab ssh ... nohup` are not documented by Google: untested here.
- Never `colab drivemount` / `colab auth` / bare `colab ssh` from Claude: they need a person at a TTY.

### Isaac Sim on Colab: not yet

Not tried. Expected blockers: Isaac Sim needs an RTX GPU (A100 and H100 have no RT cores; T4, L4
and G4 do), no Docker on Colab, and the pip `isaacsim` wheels pin a Python version that may not
match Colab's. Gazebo runs fine on the laptop CPU for our tests. Try Isaac only if a task needs
photoreal camera data or thousands of parallel envs (Isaac Lab RL).
