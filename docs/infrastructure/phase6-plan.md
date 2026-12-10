# Phase 6 Plan: Scientific Quality, Metadata Reliability, and Governance

## 1. Transition from Automation Roadmap to Scientific Quality Roadmap

With OpenDatasets reaching 1,000 curated dataset records, Phase 6 shifts focus from rapid catalog expansion and initial community-automation scaffolding to **scientific quality, metadata reliability, and governance**.

- **Previous Phase 6 Automation Roadmap**: Focused on automated issue triage, draft generation, and routine report commits.
- **Revised Phase 6 Scientific Quality Roadmap**: Prioritizes:
  1. **Task 6.01 (Quality Baseline & Applicability Model)**: Establish a reproducible post-1,000 baseline (`docs/quality/phase6-baseline.json`, `docs/quality/phase6-review-queue.json`), formalize the 5-state applicability model (`present`, `declared_unknown`, `unavailable_from_source`, `not_applicable`, `missing_needs_review`), and separate structural validation from scientific source verification.
  2. **Provenance & Registry-First Normalization**: Preserve all historical verifier identities, verification dates, and verification notes while preparing a registry-first approach for future identity normalization and dataset relationships.
  3. **Conservative Adjudication**: Never automatically remove or merge semantic duplicate candidates; route all findings through structured review queues.

## 2. Stale and Conflicting Documentation Claims

During the post-1,000 audit, the following documentation alignment rules were established:
- Historical audit snapshots (e.g., `docs/audits/`, `docs/metadata-audit.md`, `docs/research-verification-manifest.md`) are **preserved as point-in-time historical records** and must not be retroactively rewritten.
- Future milestone-level reports (such as `docs/quality/phase6-baseline.json` and `docs/quality/phase6-baseline.md`) are committed at milestone boundaries.
- **Routine generated reports** (e.g., per-PR or scheduled CI audit outputs) must remain **CI artifacts** rather than being committed to the repository, preventing git history bloat and merge conflicts.

## 3. Reproducibility & Governance Standards

Every milestone baseline report records:
- `baseline_format_version`
- `source_commit_sha`
- `dataset_catalog_digest` (SHA-256 over sorted dataset files)
- `applicability_rules_version`
- `audit_methodology_version`
- `record_count`

Identical inputs must produce byte-identical JSON, Markdown, and CSV outputs.
