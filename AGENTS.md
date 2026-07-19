# AGENTS.md

## Scope
- This file applies to the `pida_robot/` repository root and its subdirectories.

## Git Workflow
- Use Git only from WSL/Ubuntu for this repository.
- Do not run Windows Git, Git Bash Git, or PowerShell Git commands for repository status, diff, commit, branch, checkout, worktree, pull, or push operations.
- From Windows tooling, invoke Git through WSL, for example `wsl -e /bin/bash -lc 'cd /mnt/b/workspace/git/pida_robot && git status -uno'`.
- Keep Git worktree metadata in WSL path form (`/mnt/b/...`) rather than Windows path form (`B:/...`) so WSL Git can resolve linked worktrees.
- Do not commit local agent worktrees such as `**/.claude/worktrees/`.

## Line Endings
- Prefer LF line endings for shell scripts and repository automation used from WSL.
