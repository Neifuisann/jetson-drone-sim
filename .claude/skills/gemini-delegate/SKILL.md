---
name: gemini-delegate
description: Hand bulk reading, log/journal digging, web lookups, first drafts and second-opinion diff reviews to Gemini (scripts/gemini.sh, Antigravity CLI on the user's Google AI Pro quota) to save Claude's weekly quota; and run GPU jobs on Colab (colab CLI). Use when a task needs reading more than ~3 large files or long logs to answer one question, a web lookup, a draft, a second review, or a GPU; or when the user says "ask gemini", "use gemini", "save quota", "run on colab".
---

# Delegate to Gemini / Colab

Full notes: docs/gemini-colab.md. Gemini answers are a second model's claims: verify before acting.

## Gemini

1. Write a self-contained prompt: the question, the file paths/globs to read, the output shape
   ("bullet list, file:line for every claim, under 200 words"). Gemini does not see this chat.
2. Run in the background if it may take > 2 min, else foreground with a 10 min Bash timeout:
   `scripts/gemini.sh "<prompt>"` (read-only), or `cmd | scripts/gemini.sh -` for piped input.
3. stderr ends with `[gemini <conversation_id> ...]`. For a follow-up on the same material use
   `scripts/gemini.sh --continue <conversation_id> "..."`.
4. Spot-check 1-2 cited file:line claims with Read/grep before using the answer.
5. `--write` only inside a separate git worktree no one else is editing; review its diff yourself.

Do not delegate: hardware actions (ssh jetson/pi, FC serial, param changes), commits/pushes,
anything the user must read word for word, or a task Claude can finish in 1-3 tool calls
(a Gemini call costs ~25-35 s).

Several independent reading questions: start them as parallel background Bash calls.

## Colab GPU

`colab` needs a one-time browser sign-in by the user (`colab sessions`). If it prints an
auth URL, stop and ask the user to run `colab sessions` in a terminal.
Always `colab new -s <name> --gpu <T4|L4|G4|A100|H100>` (exact spelling: a typo becomes A100),
and always `colab stop -s <name>` when done, even after a failure. Check `colab usage` before
long jobs and tell the user the expected compute-unit cost. Never run `colab drivemount`,
`colab auth`, or `colab ssh` without `-- CMD`.
