#!/usr/bin/env python3
"""Find broken links and dead file paths in the docs. Run it after moving or renaming anything.

  python3 scripts/check_docs.py            # links between .md files: must be 0
  python3 scripts/check_docs.py --paths    # also `real/...`, `scripts/...`, `docs/...`, `sim/...` paths named in the text of the topic docs
                                           # (journals may name files that are long gone, so they are left out here)
Exit 1 if a link is broken.
"""
import glob
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
docs = [f for f in ["CLAUDE.md", "AGENTS.md", "GEMINI.md", "README.md"] if os.path.exists(f)]
for pat in ("docs/*.md", "docs/journal/*.md", "real/**/README.md", ".claude/skills/*/SKILL.md", "sim/**/README.md", "rl/README.md"):
    docs += [f for f in glob.glob(pat, recursive=True) if "/work/" not in f and "/build" not in f]
bad = []
for f in docs:
    for n, ln in enumerate(open(f, errors="replace"), 1):
        for q in re.finditer(r"\]\(([^)#\s]+)(#[^)]*)?\)", ln):
            p = q.group(1)
            if "://" in p or p.startswith("mailto:"):
                continue
            if not os.path.exists(os.path.join(os.path.dirname(f), p)):
                bad.append("%s:%d link %s" % (f, n, p))
        if "--paths" in sys.argv and "/journal/" not in f:
            for q in re.finditer(r"(?<![\w/~.\-])((?:real|scripts|docs|sim|rl)/[\w./\-]+\.\w{2,6})(?![\w*{<])", ln):
                if not os.path.exists(q.group(1)) and not glob.glob(q.group(1) + "*"):
                    print("%s:%d names %s" % (f, n, q.group(1)))
print("\n".join(bad))
print("%d files, %d broken links" % (len(docs), len(bad)))
sys.exit(1 if bad else 0)
