#!/usr/bin/env python3
"""Post-1000 Scientific Quality Baseline Audit for OpenDatasets (Phase 6, Task 6.01).

Reuses existing audit infrastructure (audit_metadata_quality, audit_semantic_duplicates)
and applies the 5-state applicability model from docs/quality/applicability-rules.json
to produce deterministic, reproducible baseline and review-queue reports.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_metadata_quality import (  # noqa: E402
    audit_catalog_metadata_quality,
    is_geographic_coverage_applicable,
    is_language_applicable,
)
from scripts.audit_semantic_duplicates import (  # noqa: E402
    audit_catalog_semantic_duplicates,
)
from scripts.monitor_source_links import extract_dataset_urls  # noqa: E402

BASELINE_FORMAT_VERSION = "1.0.0"
AUDIT_METHODOLOGY_VERSION = "1.0.0"

DEFAULT_DATASETS_DIR = REPO_ROOT / "data" / "datasets"
DEFAULT_RULES_PATH = REPO_ROOT / "docs" / "quality" / "applicability-rules.json"
DEFAULT_BASELINE_JSON = REPO_ROOT / "docs" / "quality" / "phase6-baseline.json"
DEFAULT_BASELINE_MD = REPO_ROOT / "docs" / "quality" / "phase6-baseline.md"
DEFAULT_QUEUE_JSON = REPO_ROOT / "docs" / "quality" / "phase6-review-queue.json"
DEFAULT_QUEUE_CSV = REPO_ROOT / "docs" / "quality" / "phase6-review-queue.csv"

APPLICABILITY_STATES = (
    "present",
    "declared_unknown",
    "unavailable_from_source",
    "not_applicable",
    "missing_needs_review",
)

PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

URL_FIELDS = (
    "homepage",
    "homepage_url",
    "download_url",
    "paper_url",
    "repository_url",
    "license_url",
    "documentation_url",
)


def get_source_commit_sha(repo_root: Path = REPO_ROOT) -> str:
    """Return the current git HEAD commit SHA, or 'unknown' if unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def compute_catalog_digest(datasets_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over all sorted dataset JSON files."""
    hasher = hashlib.sha256()
    for path in sorted(datasets_dir.glob("*.json"), key=lambda p: p.name):
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        hasher.update(f"{path.name}:{file_hash}\n".encode("utf-8"))
    return hasher.hexdigest()


def load_applicability_rules(rules_path: Path = DEFAULT_RULES_PATH) -> dict[str, Any]:
    """Load applicability rules JSON."""
    with rules_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_datasets(datasets_dir: Path) -> list[dict[str, Any]]:
    """Load all dataset JSON records sorted deterministically by filename/id."""
    datasets: list[dict[str, Any]] = []
    for path in sorted(datasets_dir.glob("*.json"), key=lambda p: p.name):
        with path.open("r", encoding="utf-8") as f:
            datasets.append(json.load(f))
    datasets.sort(key=lambda d: str(d.get("id", "")))
    return datasets


def is_valid_language_identifier(code: str, rules: dict[str, Any]) -> bool:
    """Syntactically validate ISO 639-1, ISO 639-3, or BCP 47 language identifier via regex.

    Note: This is syntactic pattern validation, not an authoritative ISO/BCP 47 registry lookup.
    """
    if not isinstance(code, str) or not code.strip():
        return False
    pattern = rules.get("language_rules", {}).get(
        "identifier_regex",
        r"^(?:[a-z]{2,3})(?:-[A-Z][a-z]{3})?(?:-(?:[A-Z]{2}|[0-9]{3}))?(?:-[a-zA-Z0-9]{5,8})*$|^multilingual$",
    )
    return bool(re.match(pattern, code.strip()))


def _is_linguistic_dataset(dataset: dict[str, Any], rules: dict[str, Any]) -> bool:
    """Determine if language is applicable based on existing helper + task/modality signals."""
    if is_language_applicable(dataset):
        return True
    lang_rules = rules.get("language_rules", {})
    applicable_tokens = set(lang_rules.get("applicable_tasks_and_characteristics", []))
    tasks = {str(t).lower() for t in (dataset.get("tasks") or [])}
    modalities = {str(m).lower() for m in (dataset.get("modalities") or [])}
    tags = {str(t).lower() for t in (dataset.get("tags") or [])}
    combined = tasks | modalities | tags
    return bool(combined & applicable_tokens)


def classify_field_applicability(
    dataset: dict[str, Any],
    field_name: str,
    rules: dict[str, Any],
) -> str:
    """Classify a field into one of the 5 applicability states.

    Never infers 'unavailable_from_source' simply because a field is missing.
    """
    declared_unknown = set(rules.get("declared_unknown_tokens", []))
    unavailable_tokens = set(rules.get("unavailable_from_source_tokens", []))

    val = dataset.get("languages") if field_name == "language" and "languages" in dataset else dataset.get(field_name)

    # Check explicit unavailability markers
    if isinstance(val, str) and val.strip().lower() in unavailable_tokens:
        return "unavailable_from_source"

    # Check explicit declared unknown markers
    if isinstance(val, str) and val.strip().lower() in declared_unknown:
        return "declared_unknown"

    # Field-specific applicability
    if field_name == "language":
        if isinstance(val, list) and len(val) > 0:
            if all(str(v).strip().lower() in declared_unknown for v in val):
                return "declared_unknown"
            return "present"
        if isinstance(val, str) and val.strip():
            return "present"
        if not _is_linguistic_dataset(dataset, rules):
            return "not_applicable"
        return "missing_needs_review"

    if field_name == "geographic_coverage":
        if isinstance(val, (list, str)) and val:
            return "present"
        if not is_geographic_coverage_applicable(dataset):
            return "not_applicable"
        return "missing_needs_review"

    if field_name == "commercial_use":
        lic = dataset.get("license")
        cu_val = lic.get("commercial_use") if isinstance(lic, dict) else val
        if isinstance(cu_val, bool):
            return "present"
        if isinstance(cu_val, str):
            norm = cu_val.strip().lower()
            if norm in ("allowed", "forbidden", "conditional", "restricted", "true", "false", "yes", "no"):
                return "present"
            if norm in declared_unknown:
                return "declared_unknown"
        return "missing_needs_review"

    if field_name == "doi":
        if isinstance(val, str) and val.strip():
            return "present"
        if dataset.get("paper_url") or dataset.get("citation"):
            return "missing_needs_review"
        return "not_applicable"

    if field_name == "splits":
        if isinstance(val, dict) and len(val) > 0:
            return "present"
        return "missing_needs_review"

    if field_name == "sample_count":
        if isinstance(val, (int, float)) and val > 0:
            return "present"
        return "missing_needs_review"

    # Generic fallback (license, citation, etc.)
    if val is not None and val != "" and val != []:
        return "present"
    return "missing_needs_review"


def extract_unique_source_urls(datasets: list[dict[str, Any]]) -> set[str]:
    """Collect unique monitored source URLs across all dataset records."""
    urls: set[str] = set()
    for ds in datasets:
        for field in URL_FIELDS:
            val = ds.get(field)
            if isinstance(val, str) and val.strip().startswith(("http://", "https://")):
                urls.add(val.strip())
        for link_field in ("source_links", "source_references"):
            for link in ds.get(link_field) or []:
                if isinstance(link, str) and link.strip().startswith(("http://", "https://")):
                    urls.add(link.strip())
                elif isinstance(link, dict):
                    u = link.get("url")
                    if isinstance(u, str) and u.strip().startswith(("http://", "https://")):
                        urls.add(u.strip())
    return urls


def build_review_queue(
    datasets: list[dict[str, Any]],
    mq_report: dict[str, Any],
    sd_report: dict[str, Any],
    rules: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build a deduplicated, deterministically ordered review queue.

    Allows multiple distinct findings per dataset without duplicating identical findings.
    Does not automatically remove or merge duplicate candidates.
    """
    items: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, str]] = set()

    def add_item(
        dataset_id: str,
        issue_type: str,
        affected_field: str,
        current_value: Any,
        review_reason: str,
        priority: str,
        evidence_references: list[str],
        recommended_action: str,
    ) -> None:
        key = (dataset_id, issue_type, affected_field, review_reason)
        if key in seen_keys:
            return
        seen_keys.add(key)
        items.append(
            {
                "dataset_id": dataset_id,
                "issue_type": issue_type,
                "affected_field": affected_field,
                "current_value": current_value,
                "review_reason": review_reason,
                "priority": priority,
                "evidence_references": sorted(set(evidence_references)),
                "recommended_action": recommended_action,
            }
        )

    for ds in datasets:
        ds_id = str(ds.get("id", ""))
        evidence = [
            str(ds[f]).strip()
            for f in ("homepage", "paper_url", "repository_url", "license_url")
            if isinstance(ds.get(f), str) and ds.get(f).strip()
        ]

        # 1. License status unknown / unspecified
        lic = ds.get("license")
        if isinstance(lic, dict):
            lic_str = str(lic.get("status") or lic.get("name") or "").strip().lower()
        else:
            lic_str = str(lic).strip().lower() if lic is not None else ""
        if not lic_str or lic_str in ("unknown", "unspecified", "unspecified_by_source", "none", "n/a"):
            add_item(
                dataset_id=ds_id,
                issue_type="license_review",
                affected_field="license",
                current_value=lic,
                review_reason="License is unknown or unspecified by source",
                priority="high",
                evidence_references=evidence,
                recommended_action="Verify authoritative source license and update license/license_url.",
            )

        # 2. Commercial use unknown / conditional / missing
        cu_val = lic.get("commercial_use") if isinstance(lic, dict) else ds.get("commercial_use")
        cu_norm = str(cu_val).strip().lower() if isinstance(cu_val, str) else cu_val
        if isinstance(cu_val, bool) or cu_norm in ("allowed", "forbidden", "true", "false", "yes", "no"):
            pass
        elif cu_norm in ("conditional", "restricted"):
            add_item(
                dataset_id=ds_id,
                issue_type="commercial_use_review",
                affected_field="commercial_use",
                current_value=cu_val,
                review_reason="Commercial use is conditional or restricted and requires review",
                priority="medium",
                evidence_references=evidence,
                recommended_action="Document commercial_use conditions from authoritative license terms.",
            )
        else:
            add_item(
                dataset_id=ds_id,
                issue_type="commercial_use_review",
                affected_field="commercial_use",
                current_value=cu_val,
                review_reason="Commercial use permission is unknown or missing",
                priority="medium",
                evidence_references=evidence,
                recommended_action="Determine commercial_use from authoritative license terms.",
            )

        # 2b. Missing citation
        if not ds.get("citation"):
            add_item(
                dataset_id=ds_id,
                issue_type="citation_review",
                affected_field="citation",
                current_value=None,
                review_reason="Dataset record is missing citation metadata",
                priority="medium",
                evidence_references=evidence,
                recommended_action="Add authoritative paper citation or official dataset citation.",
            )

        # 3. Language applicability & identifier validation
        lang_val = ds.get("languages") if "languages" in ds else ds.get("language")
        lang_state = classify_field_applicability(ds, "language", rules)
        if lang_state == "missing_needs_review":
            add_item(
                dataset_id=ds_id,
                issue_type="applicability_missing_field",
                affected_field="languages",
                current_value=lang_val,
                review_reason="Language is applicable for dataset tasks/modalities but missing",
                priority="medium",
                evidence_references=evidence,
                recommended_action="Add ISO 639-1, ISO 639-3, or BCP 47 language codes.",
            )
        elif lang_state == "present":
            langs = lang_val
            lang_list = langs if isinstance(langs, list) else [langs]
            invalid_langs = [
                str(l) for l in lang_list if not is_valid_language_identifier(str(l), rules)
            ]
            if invalid_langs:
                add_item(
                    dataset_id=ds_id,
                    issue_type="invalid_language_identifier",
                    affected_field="languages",
                    current_value=invalid_langs,
                    review_reason="Language identifier does not match ISO 639-1, ISO 639-3, or BCP 47",
                    priority="low",
                    evidence_references=evidence,
                    recommended_action="Normalize language identifiers to ISO 639-1, ISO 639-3, or BCP 47.",
                )

        # 4. Provisional verification status
        ver_status = str((ds.get("verification") or {}).get("status") or ds.get("verified_status") or "").lower()
        if ver_status == "provisional":
            add_item(
                dataset_id=ds_id,
                issue_type="provisional_verification",
                affected_field="verified_status",
                current_value=ver_status,
                review_reason="Record is marked provisional and requires scientific verification",
                priority="medium",
                evidence_references=evidence,
                recommended_action="Complete scientific source verification and promote to verified.",
            )

    # 5. Semantic duplicate candidates (do not auto-remove or merge)
    for pair in sd_report.get("candidate_pairs", []):
        id_a = str(pair.get("dataset_a", {}).get("id", pair.get("id_a", "")))
        id_b = str(pair.get("dataset_b", {}).get("id", pair.get("id_b", "")))
        conf = pair.get("confidence", "medium")
        if id_a and id_b:
            add_item(
                dataset_id=id_a,
                issue_type="semantic_duplicate_candidate",
                affected_field="id",
                current_value=id_b,
                review_reason=f"Potential semantic duplicate with {id_b} (confidence: {conf})",
                priority="high" if conf == "high" else "low",
                evidence_references=[],
                recommended_action="Manually adjudicate whether pair represents distinct datasets or a duplicate.",
            )

    items.sort(
        key=lambda x: (
            PRIORITY_ORDER.get(x["priority"], 99),
            x["dataset_id"],
            x["issue_type"],
            x["affected_field"],
            x["review_reason"],
        )
    )
    return items


def run_baseline_audit(
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    rules_path: Path = DEFAULT_RULES_PATH,
    output_baseline_json: Path = DEFAULT_BASELINE_JSON,
    output_baseline_md: Path = DEFAULT_BASELINE_MD,
    output_queue_json: Path = DEFAULT_QUEUE_JSON,
    output_queue_csv: Path = DEFAULT_QUEUE_CSV,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute the Phase 6 Task 6.01 baseline audit and write all outputs deterministically."""
    rules = load_applicability_rules(rules_path)
    datasets = load_datasets(datasets_dir)
    catalog_digest = compute_catalog_digest(datasets_dir)
    commit_sha = get_source_commit_sha()

    mq_report = audit_catalog_metadata_quality(datasets)
    sd_report = audit_catalog_semantic_duplicates(datasets)

    # Recalculate metrics from actual repository state
    total_records = len(datasets)
    readiness_summary = mq_report.get("research_readiness_summary", {})
    licensing_summary = mq_report.get("licensing_summary", {})
    completeness = mq_report.get("completeness_breakdown", {})

    verified_counts = Counter(
        str((ds.get("verification") or {}).get("status") or ds.get("verified_status") or "unknown").lower()
        for ds in datasets
    )
    records_with_citations = sum(1 for ds in datasets if ds.get("citation"))
    records_with_doi = sum(
        1 for ds in datasets
        if (isinstance(ds.get("citation"), dict) and ds["citation"].get("doi")) or ds.get("doi")
    )
    commercial_use_unknown = licensing_summary.get("commercial_use_breakdown", {}).get("unknown", 0)
    url_refs = extract_dataset_urls(datasets_dir)
    total_url_references = len(url_refs)
    unique_urls = {ref.url for ref in url_refs}
    rules_digest = hashlib.sha256(rules_path.read_bytes()).hexdigest()

    distinct_dates = sorted(
        {
            str((ds.get("verification") or {}).get("verified_date") or ds.get("verified_date"))
            for ds in datasets
            if (ds.get("verification") or {}).get("verified_date") or ds.get("verified_date")
        }
    )
    distinct_verifiers = sorted(
        {
            str((ds.get("verification") or {}).get("verified_by") or ds.get("verified_by"))
            for ds in datasets
            if (ds.get("verification") or {}).get("verified_by") or ds.get("verified_by")
        }
    )

    # Applicability matrix counts across key fields
    tracked_fields = ("language", "geographic_coverage", "license", "commercial_use", "doi", "splits", "sample_count")
    applicability_summary: dict[str, dict[str, int]] = {
        field: {state: 0 for state in APPLICABILITY_STATES} for field in tracked_fields
    }
    for ds in datasets:
        for field in tracked_fields:
            state = classify_field_applicability(ds, field, rules)
            applicability_summary[field][state] += 1

    review_queue = build_review_queue(datasets, mq_report, sd_report, rules)
    priority_counts = Counter(item["priority"] for item in review_queue)
    issue_type_counts = Counter(item["issue_type"] for item in review_queue)

    baseline_report: dict[str, Any] = {
        "reproducibility": {
            "baseline_format_version": BASELINE_FORMAT_VERSION,
            "source_commit_sha": commit_sha,
            "dataset_catalog_digest": catalog_digest,
            "applicability_rules_version": rules.get("rules_version", "1.0.0"),
            "applicability_rules_digest": rules_digest,
            "audit_methodology_version": AUDIT_METHODOLOGY_VERSION,
            "record_count": total_records,
        },
        "metrics": {
            "total_dataset_records": total_records,
            "average_metadata_completeness_pct": completeness.get("exact_average_pct"),
            "research_readiness": readiness_summary,
            "verification_status": dict(sorted(verified_counts.items())),
            "records_with_citations": records_with_citations,
            "records_with_doi": records_with_doi,
            "licensing": licensing_summary,
            "commercial_use_unknown": commercial_use_unknown,
            "semantic_duplicate_candidate_pairs": len(sd_report.get("candidate_pairs", [])),
            "confirmed_duplicates": sd_report.get("audit_metadata", {}).get("confirmed_duplicates", 0),
            "total_url_references": total_url_references,
            "unique_monitored_source_urls": len(unique_urls),
            "distinct_verification_dates_count": len(distinct_dates),
            "distinct_verifier_identities_count": len(distinct_verifiers),
        },
        "provenance_registry": {
            "note": "Registry-first preservation of historical verifier identities and dates; structural validation is distinct from scientific source verification.",
            "distinct_verification_dates": distinct_dates,
            "distinct_verifier_identities": distinct_verifiers,
        },
        "applicability_summary": applicability_summary,
        "review_queue_summary": {
            "total_findings": len(review_queue),
            "by_priority": dict(sorted(priority_counts.items())),
            "by_issue_type": dict(sorted(issue_type_counts.items())),
        },
    }

    queue_payload = {
        "reproducibility": baseline_report["reproducibility"],
        "total_findings": len(review_queue),
        "findings": review_queue,
    }

    # Ensure output directories exist
    for out_path in (output_baseline_json, output_baseline_md, output_queue_json, output_queue_csv):
        out_path.parent.mkdir(parents=True, exist_ok=True)

    output_baseline_json.write_text(
        json.dumps(baseline_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    output_queue_json.write_text(
        json.dumps(queue_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    with output_queue_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset_id",
                "issue_type",
                "affected_field",
                "current_value",
                "review_reason",
                "priority",
                "evidence_references",
                "recommended_action",
            ],
        )
        writer.writeheader()
        for item in review_queue:
            row = dict(item)
            row["evidence_references"] = ";".join(item["evidence_references"])
            writer.writerow(row)

    md_lines = [
        "# OpenDatasets Phase 6 Quality Baseline (Post-1000)",
        "",
        "## Reproducibility Metadata",
        f"- **Baseline Format Version**: `{BASELINE_FORMAT_VERSION}`",
        f"- **Source Commit SHA**: `{commit_sha}`",
        f"- **Dataset Catalog Digest (SHA-256)**: `{catalog_digest}`",
        f"- **Applicability Rules Version**: `{rules.get('rules_version', '1.0.0')}`",
        f"- **Audit Methodology Version**: `{AUDIT_METHODOLOGY_VERSION}`",
        f"- **Record Count**: `{total_records}`",
        "",
        "## Recalculated Quality Metrics",
        f"- **Total Dataset Records**: {total_records}",
        f"- **Average Metadata Completeness**: {completeness.get('average_completeness_pct')}%",
        f"- **Records with Citations**: {records_with_citations}",
        f"- **Records with DOI**: {records_with_doi}",
        f"- **Commercial Use Unknown**: {commercial_use_unknown}",
        f"- **Semantic Duplicate Candidate Pairs**: {len(sd_report.get('candidate_pairs', []))}",
        f"- **Unique Monitored Source URLs**: {len(unique_urls)}",
        f"- **Distinct Verification Dates**: {len(distinct_dates)}",
        f"- **Distinct Verifier Identities**: {len(distinct_verifiers)}",
        "",
        "## Review Queue Summary",
        f"- **Total Findings**: {len(review_queue)}",
    ]
    for prio, cnt in sorted(priority_counts.items()):
        md_lines.append(f"- **Priority `{prio}`**: {cnt}")
    output_baseline_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return baseline_report, review_queue


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OpenDatasets Phase 6 post-1000 baseline audit.")
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--rules-path", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--baseline-json", type=Path, default=DEFAULT_BASELINE_JSON)
    parser.add_argument("--baseline-md", type=Path, default=DEFAULT_BASELINE_MD)
    parser.add_argument("--queue-json", type=Path, default=DEFAULT_QUEUE_JSON)
    parser.add_argument("--queue-csv", type=Path, default=DEFAULT_QUEUE_CSV)
    args = parser.parse_args()

    baseline, queue = run_baseline_audit(
        datasets_dir=args.datasets_dir,
        rules_path=args.rules_path,
        output_baseline_json=args.baseline_json,
        output_baseline_md=args.baseline_md,
        output_queue_json=args.queue_json,
        output_queue_csv=args.queue_csv,
    )
    print(
        f"Baseline audit complete: {baseline['reproducibility']['record_count']} records, "
        f"{len(queue)} review queue findings."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
