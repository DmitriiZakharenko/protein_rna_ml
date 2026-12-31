# Project rules (protein-RNA binding prediction)

These rules were set by the project owner and apply to every session in this repository, on top of the global rules in `~/.claude/CLAUDE.md`.

## Log and wiki are part of every task

- Every action that changes files, data, results or decisions gets one dated line in `wiki/log.md` in the same session. Results with numbers also get an entry in `EXPERIMENT_LOG.md` (hypothesis, data, result with interval, limits, files).
- The structure of the project is kept in the wiki (`wiki/INDEX.md`). When something changes, the matching page is updated before the task is closed: `wiki/vm.md` (VM layout), `wiki/data-map.md` (where data live), `wiki/tasks.md` (open work), `wiki/results-index.md` (numbers and their files), `wiki/decisions.md` (rules and decisions), `wiki/sources-thesis-data.md`, `wiki/people-and-requests.md`. `SCRIPTS.md` gets a row for every new script.
- A task is closed only when code, documents, wiki and log agree.

## Git workflow (owner decision of 2026-12-31)

- All work goes through commits, pulls and pushes. Commits are small and logical, messages in English, no attribution lines. After a batch of work the commits are pushed to `origin/main`. The GPU VM receives code by `git pull`, so an unpushed commit does not exist for the VM.
- Never force-push, rebase, reset or rewrite history. Files are not deleted, moved or overwritten without asking first, and the target is looked at before.
- Files modified by something other than the current task (for example the KDBI-RP audit scripts) are not committed by an unrelated task.
- The KDBI-RP tables in `data/external/kd_audit/` are not changed until the owner decides (`docs/OPEN_QUESTIONS_FOR_OWNER.md`).

## Method

- No pseudo-methods. A test has a hypothesis, the data, controls that can fail, a decision rule written before the run, and an interval that matches the unit of independence (clusters, not rows). A number is quoted only with its file. What was not checked is marked "not verified" with the command or file that would check it.
- Scripts have a selftest on planted data and pass `preflight_lint.py` before they go to the VM.
- Nothing is run on the VM from this machine. Commands are handed over, read-only first. Packages are not installed without approval.
