"""Tests for Phase 6 Task 6.01 Post-1000 Scientific Quality Baseline."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_post1000_baseline import (
    APPLICABILITY_STATES,
    DEFAULT_BASELINE_JSON,
    DEFAULT_DATASETS_DIR,
    DEFAULT_QUEUE_JSON,
    DEFAULT_RULES_PATH,
    classify_field_applicability,
    compute_catalog_digest,
    is_valid_language_identifier,
    load_applicability_rules,
    run_baseline_audit,
)


def test_baseline_count_reconciliation() -> None:
    """Baseline JSON record count and readiness tiers reconcile to 1,000."""
    baseline = json.loads(DEFAULT_BASELINE_JSON.read_text(encoding="utf-8"))
    metrics = baseline["metrics"]
    assert baseline["reproducibility"]["record_count"] == 1000
    assert metrics["total_dataset_records"] == 1000

    tiers = metrics["research_readiness"]["tier_distribution"]
    assert sum(tiers.values()) == 1000

    ver_counts = metrics["verification_status"]
    assert sum(ver_counts.values()) == 1000


def test_existing_audit_compatibility() -> None:
    """Baseline metrics match existing audit_metadata_quality and audit_semantic_duplicates outputs."""
    baseline = json.loads(DEFAULT_BASELINE_JSON.read_text(encoding="utf-8"))
    metrics = baseline["metrics"]
    assert metrics["research_readiness"]["tier_distribution"]["Ready for Evaluation"] == 670
    assert metrics["research_readiness"]["tier_distribution"]["Documented with Caveats"] == 224
    assert metrics["research_readiness"]["tier_distribution"]["Needs Information Review"] == 106
    assert metrics["semantic_duplicate_candidate_pairs"] == 142
    assert metrics["confirmed_duplicates"] == 0


def test_deterministic_output(tmp_path: Path) -> None:
    """Running the baseline audit twice on identical inputs produces byte-identical outputs."""
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    run_baseline_audit(
        datasets_dir=DEFAULT_DATASETS_DIR,
        rules_path=DEFAULT_RULES_PATH,
        output_baseline_json=out1 / "baseline.json",
        output_baseline_md=out1 / "baseline.md",
        output_queue_json=out1 / "queue.json",
        output_queue_csv=out1 / "queue.csv",
    )
    run_baseline_audit(
        datasets_dir=DEFAULT_DATASETS_DIR,
        rules_path=DEFAULT_RULES_PATH,
        output_baseline_json=out2 / "baseline.json",
        output_baseline_md=out2 / "baseline.md",
        output_queue_json=out2 / "queue.json",
        output_queue_csv=out2 / "queue.csv",
    )

    for fname in ("baseline.json", "baseline.md", "queue.json", "queue.csv"):
        assert (out1 / fname).read_bytes() == (out2 / fname).read_bytes()


def test_dataset_directory_sha256_integrity() -> None:
    """Catalog digest in baseline matches live SHA-256 of data/datasets."""
    baseline = json.loads(DEFAULT_BASELINE_JSON.read_text(encoding="utf-8"))
    live_digest = compute_catalog_digest(DEFAULT_DATASETS_DIR)
    assert baseline["reproducibility"]["dataset_catalog_digest"] == live_digest


def test_applicability_rules_five_states_and_languages() -> None:
    """Verify 5-state applicability model and ISO 639-1 / ISO 639-3 / BCP 47 support."""
    rules = load_applicability_rules(DEFAULT_RULES_PATH)
    assert tuple(rules["applicability_states"]) == APPLICABILITY_STATES

    # Present
    assert classify_field_applicability({"language": ["en", "zh-Hans", "ase"]}, "language", rules) == "present"
    # Declared unknown
    assert classify_field_applicability({"language": "unknown"}, "language", rules) == "declared_unknown"
    # Unavailable from source (explicitly marked, never inferred from missing)
    assert classify_field_applicability({"language": "unavailable_from_source"}, "language", rules) == "unavailable_from_source"
    # Not applicable (non-linguistic tabular dataset)
    assert classify_field_applicability({"modalities": ["tabular"], "tasks": ["classification"]}, "language", rules) == "not_applicable"
    # Missing needs review (OCR/speech/NLP/sign-language/multilingual without language)
    for task in ("ocr", "document-understanding", "sign-language", "speech", "nlp", "multilingual"):
        assert classify_field_applicability({"tasks": [task]}, "language", rules) == "missing_needs_review"

    # Language identifier validation
    assert is_valid_language_identifier("en", rules)
    assert is_valid_language_identifier("ase", rules)
    assert is_valid_language_identifier("zh-Hans", rules)
    assert is_valid_language_identifier("pt-BR", rules)
    assert not is_valid_language_identifier("12345", rules)


def test_ambiguous_and_invalid_metadata(tmp_path: Path) -> None:
    """Ambiguous, incomplete, or invalid metadata is flagged in the review queue without crashing."""
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    sample = {
        "id": "test-ambiguous-ds",
        "license": {"status": "unknown", "name": "Unknown"},
        "tasks": ["ocr"],
        "language": ["invalid_lang_code_999"],
        "verification": {"status": "provisional"},
    }
    (ds_dir / "test-ambiguous-ds.json").write_text(json.dumps(sample), encoding="utf-8")

    _, queue = run_baseline_audit(
        datasets_dir=ds_dir,
        rules_path=DEFAULT_RULES_PATH,
        output_baseline_json=tmp_path / "b.json",
        output_baseline_md=tmp_path / "b.md",
        output_queue_json=tmp_path / "q.json",
        output_queue_csv=tmp_path / "q.csv",
    )
    issue_types = {item["issue_type"] for item in queue}
    assert "license_review" in issue_types
    assert "provisional_verification" in issue_types
    assert "invalid_language_identifier" in issue_types
    # Multiple distinct findings per dataset are allowed
    assert len(queue) >= 3


def test_review_queue_uniqueness_and_stable_ordering() -> None:
    """Review queue has no duplicate findings and maintains deterministic ordering."""
    queue_data = json.loads(DEFAULT_QUEUE_JSON.read_text(encoding="utf-8"))
    findings = queue_data["findings"]
    assert len(findings) == queue_data["total_findings"]

    keys = [
        (f["dataset_id"], f["issue_type"], f["affected_field"], f["review_reason"])
        for f in findings
    ]
    assert len(keys) == len(set(keys)), "Duplicate findings found in review queue"

    prio_rank = {"high": 0, "medium": 1, "low": 2}
    sort_keys = [
        (
            prio_rank.get(f["priority"], 99),
            f["dataset_id"],
            f["issue_type"],
            f["affected_field"],
            f["review_reason"],
        )
        for f in findings
    ]
    assert sort_keys == sorted(sort_keys), "Review queue is not deterministically sorted"


def test_source_url_extraction_matches_monitor() -> None:
    """Baseline URL counts match monitor_source_links.extract_dataset_urls."""
    from scripts.monitor_source_links import extract_dataset_urls

    baseline = json.loads(DEFAULT_BASELINE_JSON.read_text(encoding="utf-8"))
    refs = extract_dataset_urls(DEFAULT_DATASETS_DIR)
    assert baseline["metrics"]["total_url_references"] == len(refs)
    assert baseline["metrics"]["unique_monitored_source_urls"] == len({r.url for r in refs})


def test_commercial_use_states_and_citation_review(tmp_path: Path) -> None:
    """Verify commercial_use states (allowed/forbidden/bool/unknown/conditional) and missing citation."""
    rules = load_applicability_rules(DEFAULT_RULES_PATH)
    assert classify_field_applicability({"license": {"commercial_use": "allowed"}}, "commercial_use", rules) == "present"
    assert classify_field_applicability({"license": {"commercial_use": "forbidden"}}, "commercial_use", rules) == "present"
    assert classify_field_applicability({"license": {"commercial_use": False}}, "commercial_use", rules) == "present"
    assert classify_field_applicability({"license": {"commercial_use": True}}, "commercial_use", rules) == "present"
    assert classify_field_applicability({"license": {"commercial_use": "conditional"}}, "commercial_use", rules) == "present"
    assert classify_field_applicability({"license": {"commercial_use": "unknown"}}, "commercial_use", rules) == "declared_unknown"
    assert classify_field_applicability({"license": {}}, "commercial_use", rules) == "missing_needs_review"

    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    for ds_id, cu, cit in [
        ("ds-allowed", "allowed", {"paper_title": "P"}),
        ("ds-forbidden", "forbidden", {"paper_title": "P"}),
        ("ds-unknown", "unknown", None),
        ("ds-conditional", "conditional", {"paper_title": "P"}),
    ]:
        rec = {"id": ds_id, "license": {"status": "verified_open", "name": "MIT", "commercial_use": cu}}
        if cit is not None:
            rec["citation"] = cit
        (ds_dir / f"{ds_id}.json").write_text(json.dumps(rec), encoding="utf-8")

    _, queue = run_baseline_audit(
        datasets_dir=ds_dir,
        rules_path=DEFAULT_RULES_PATH,
        output_baseline_json=tmp_path / "b.json",
        output_baseline_md=tmp_path / "b.md",
        output_queue_json=tmp_path / "q.json",
        output_queue_csv=tmp_path / "q.csv",
    )
    cu_ids = {f["dataset_id"] for f in queue if f["issue_type"] == "commercial_use_review"}
    assert cu_ids == {"ds-unknown", "ds-conditional"}
    cit_ids = {f["dataset_id"] for f in queue if f["issue_type"] == "citation_review"}
    assert cit_ids == {"ds-unknown"}


