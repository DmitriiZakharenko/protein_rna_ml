# Decisions and rules

| Rule or decision | Reason | Where recorded |
|---|---|---|
| Chat in Russian, every written document, README, comment and commit message in English | Project owner instruction | `~/.claude/CLAUDE.md` |
| Documents: descriptive and neutral tone, no semicolons joining clauses, no dashes as pauses, hyphens only in compounds and ranges | Project owner style, applied to README, log and docs on 2026-12-30 | `~/.claude/CLAUDE.md`, commit "Documents: punctuation style" |
| No commit, push, deletion, move or tag without an explicit request in the current conversation | Safety rule | `~/.claude/CLAUDE.md` |
| The KDBI-RP tables (`data/external/kd_audit/`) are not changed in the current phase | Owner instruction of 2026-12-29, findings are only recorded | `NEXT_STEPS.md` |
| Claims about new proteins use the v3b cluster split and the probe v2 with intervals that resample clusters. The old probe stays for comparison only. Probe v2 is the headline benchmark in `README.md` (owner answer of 2027-01-01) | Shortcuts found by `scripts/109` | `docs/HYPOTHESIS_TESTS.md` section 2 |
| Strata of a paired probe are defined by the anchor protein | Strata by row protein break the RNA neutrality | `scripts/114` |
| In vitro and in vivo (eCLIP) are evaluated as separate tracks and not pooled | Owner request of 2026-12-30, assays differ in negatives and shortcuts | `docs/HYPOTHESIS_TESTS.md` section 2b |
| Decision rules of a test are written before the run | Avoids choosing the rule after the result | `docs/HYPOTHESIS_TESTS.md` |
| Packages are not installed and nothing is sent to external services without approval. Public downloads by link are allowed | Safety rule | `~/.claude/CLAUDE.md` |
| iCloud files are fetched with `brctl download`, long reads run in the background | Evicted files hang the shell | `wiki/data-map.md` |
| The `share_affinity/` package carries no licence section and no working notes | Owner request of 2026-12-29 | `share_affinity/README.md` |
| Every task updates `wiki/log.md` and the matching wiki page, results with numbers go to `EXPERIMENT_LOG.md` | Owner request of 2026-12-31, so that structure, VM layout and tasks stay findable | `CLAUDE.md` of the repository |
| All work goes through commit, pull and push to `origin/main`, the VM receives code by `git pull`. No force-push, rebase, reset or unrequested deletion | Owner decision of 2026-12-31 after an unpushed commit broke a VM run | `CLAUDE.md` of the repository |
| No pseudo-methods: controls that can fail, decision rule before the run, cluster-level intervals | Owner instruction of 2026-12-31 | `CLAUDE.md`, `docs/HYPOTHESIS_TESTS.md` |
| KDBI-RP tables are not changed yet, even for the findings of the review (owner answer of 2027-01-01). The thesis eCLIP table is requested by the owner personally | Owner answers | `docs/OPEN_QUESTIONS_FOR_OWNER.md` |
| Next code: per-protein CNN on eCLIP (H2, run locally), V2 and V4 on probe v2 (stage K), H6 fine-tuning as a design first (needs more than 16 GB or truncated layers) | Owner answers of 2027-01-01 | `docs/HYPOTHESIS_TESTS.md` |
