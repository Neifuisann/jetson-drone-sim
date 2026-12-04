#!/usr/bin/env bash
# gemini.sh - hand one task to Gemini (Antigravity CLI `agy`) and print its answer.
#
# Why: Claude's weekly quota is the scarce one. Google AI Pro gives a separate Gemini quota
# (5-hour windows + a weekly cap, shared with the Antigravity IDE). Bulk reading, log digging,
# web lookups and first drafts go to Gemini; Claude checks the result. See docs/gemini-colab.md.
#
# Usage:
#   scripts/gemini.sh "question or task"            read-only (agy --mode plan: cannot edit files)
#   scripts/gemini.sh --write "task"                may edit files (accept-edits); run it in a
#                                                   git worktree, never while Claude edits the same files
#   scripts/gemini.sh --model gemini-4-neon-high "..."   pick a model (`agy models` lists them)
#   scripts/gemini.sh --continue <conversation_id> "follow-up"   reuse a conversation (saves quota)
#   echo "long prompt" | scripts/gemini.sh -         prompt from stdin
#
# Defaults and why:
#   model gemini-4-neon-medium : 25-35 s for a one-file question on 2026-12-03; high/xhigh cost
#                                more quota, use them only for hard reasoning.
#   timeout 600 s              : agy waits forever by default; a stuck run must not hang Claude.
#   read-only by default       : plan mode was checked 2026-12-03 - asked to create a file, it only
#                                wrote a plan in ~/.gemini and touched nothing.
# Output: the answer on stdout, then "[gemini <conversation_id> <s> s <tokens> tok]" on stderr.
# Every raw JSON reply is kept in ~/.cache/gemini_runs/<time>.json.
# Gemini reads GEMINI.md at the repo root (not CLAUDE.md); GEMINI.md points it at CLAUDE.md + docs/.
set -euo pipefail

model="gemini-4-neon-medium"
mode="plan"
timeout_s=600
conv=()
# Read-only shell commands Gemini may run without a prompt (headless mode silently denies the rest;
# 2026-12-03 a grep was denied and the answer came back empty). No find (-delete/-exec), no sed (-i).
allow='"command(grep)","command(rg)","command(ls)","command(cat)","command(head)","command(tail)","command(wc)","command(git log)","command(git diff)","command(git show)","command(git status)","command(git grep)"'
settings='{"permissions":{"allow":['"$allow"']}}'
while [ $# -gt 1 ]; do
  case "$1" in
    --write) mode="accept-edits"; shift ;;
    --model) model="$2"; shift 2 ;;
    --timeout) timeout_s="$2"; shift 2 ;;
    --continue) conv=(--conversation "$2"); shift 2 ;;
    *) break ;;
  esac
done
[ $# -eq 1 ] || { sed -n '2,24p' "$0"; exit 2; }
prompt="$1"
[ "$prompt" = "-" ] && prompt="$(cat)"
if [ "$mode" = plan ]; then
  prompt="$prompt

(Headless, read-only run: answer directly, write no plan, ask nothing. Shell commands other than
grep, rg, ls, cat, head, tail, wc, git log/diff/show/status/grep are auto-denied and end the run:
use your own file read and search tools instead, and no pipes into other commands.)"
fi

logdir="$HOME/.cache/gemini_runs"; mkdir -p "$logdir"
log="$logdir/$(date +%Y%m%d_%H%M%S)_$$.json"

agy -p "$prompt" --model "$model" --mode "$mode" --output-format json \
    --print-timeout "${timeout_s}s" --settings "$settings" "${conv[@]}" > "$log" 2>&1 || true

python3 - "$log" <<'EOF'
import json, sys
raw = open(sys.argv[1]).read()
try:
    d = json.loads(raw[raw.index("{"):])
except ValueError:
    sys.stderr.write("gemini.sh: no JSON reply, raw output in %s\n%s\n" % (sys.argv[1], raw[-2000:]))
    sys.exit(1)
print(d.get("response", "").rstrip())
u = d.get("usage", {})
sys.stderr.write("[gemini %s %s %.0f s %s tok]\n" % (
    d.get("conversation_id"), d.get("status"), d.get("duration_seconds", 0), u.get("total_tokens")))
for a in d.get("denied_actions", []):
    sys.stderr.write("gemini.sh: denied %s (%s) - add it to allow= in scripts/gemini.sh if read-only\n" % (a.get("action"), a.get("display_name")))
ok = d.get("status") == "SUCCESS" and d.get("response", "").strip()
sys.exit(0 if ok else 1)
EOF
