"""Tests for Phase 6 Task 6.01 Post-1000 Scientific Quality Baseline."""

from __future__ import annotations

import ast
import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.audit_metadata_quality import audit_catalog_metadata_quality
from scripts.audit_post1000_baseline import (
    APPLICABILITY_FIELD_PATHS,
    APPLICABILITY_STATES,
    DEFAULT_BASELINE_JSON,
    DEFAULT_BASELINE_MD,
    DEFAULT_DATASETS_DIR,
    DEFAULT_QUEUE_CSV,
    DEFAULT_QUEUE_JSON,
    DEFAULT_RULES_PATH,
    EVIDENCE_URL_PATHS,
    classify_field_applicability,
    compute_catalog_digest,
    extract_evidence_references,
    extract_unique_source_urls,
    get_catalog_source_commit_sha,
    is_valid_language_identifier,
    load_applicability_rules,
    load_datasets,
    resolve_record_path,
    run_baseline_audit,
)
from scripts.audit_semantic_duplicates import audit_catalog_semantic_duplicates
from scripts.audit_source_links import extract_dataset_urls
from scripts.validate_datasets import DEFAULT_SCHEMA_PATH

# Historical post-1000 milestone snapshot. These values must not track live catalog growth.
HISTORICAL_BASELINE_DIGEST = "a6dbde8e2c77f3d62d050a2313157a41baf824c9c30be3597364b59f9d0966d9"
HISTORICAL_CATALOG_SOURCE_COMMIT = "f06e57124dd35b53b850063b492ce24eaafb693c"
HISTORICAL_RECORD_COUNT = 1000


def _schema_has_path(schema: dict, path: tuple[str, ...]) -> bool:
    """Return True when a property path exists in the JSON schema."""
    node = schema
    for segment in path:
        properties = node.get("properties")
        if not isinstance(properties, dict) or segment not in properties:
            return False
        node = properties[segment]
    return True


def _copy_datasets(destination: Path, names: tuple[str, ...]) -> None:
    """Copy real catalog records into an isolated fixture directory."""
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(DEFAULT_DATASETS_DIR / name, destination / name)


def test_baseline_count_reconciliation() -> None:
    """Historical baseline counts, readiness tiers, and applicability rows reconcile to 1,000."""
    baseline = json.loads(DEFAULT_BASELINE_JSON.read_text(encoding="utf-8"))
    metrics = baseline["metrics"]
    assert baseline["reproducibility"]["record_count"] == HISTORICAL_RECORD_COUNT
    assert metrics["total_dataset_records"] == HISTORICAL_RECORD_COUNT

    tiers = metrics["research_readiness"]["tier_distribution"]
    assert sum(tiers.values()) == HISTORICAL_RECORD_COUNT

    ver_counts = metrics["verification_status"]
    assert sum(ver_counts.values()) == HISTORICAL_RECORD_COUNT

    for field, states in baseline["applicability_summary"].items():
        assert set(states) == set(APPLICABILITY_STATES), field
        assert sum(states.values()) == HISTORICAL_RECORD_COUNT, field


def test_historical_snapshot_metrics() -> None:
    """Pinned post-1000 metrics remain stable as the live catalog grows."""
    baseline = json.loads(DEFAULT_BASELINE_JSON.read_text(encoding="utf-8"))
    metrics = baseline["metrics"]
    applicability = baseline["applicability_summary"]

    assert metrics["average_metadata_completeness_pct"] == 78.9338
    assert metrics["records_with_citations"] == 992
    assert metrics["records_with_doi"] == 841
    assert metrics["commercial_use_unknown"] == 161
    assert metrics["semantic_duplicate_candidate_pairs"] == 142
    assert metrics["confirmed_duplicates"] == 0
    assert metrics["total_url_references"] == 6129
    assert metrics["unique_monitored_source_urls"] == 2976
    assert metrics["distinct_verification_dates_count"] == 25
    assert metrics["distinct_verifier_identities_count"] == 9

    tiers = metrics["research_readiness"]["tier_distribution"]
    assert tiers["Ready for Evaluation"] == 670
    assert tiers["Documented with Caveats"] == 224
    assert tiers["Needs Information Review"] == 106

    # Nested schema paths must produce real applicability values, not blanket "missing".
    assert applicability["doi"]["present"] == metrics["records_with_doi"]
    assert applicability["doi"]["missing_needs_review"] == 151
    assert applicability["doi"]["not_applicable"] == 8
    assert applicability["sample_count"]["present"] == 916
    assert applicability["sample_count"]["declared_unknown"] == 40
    assert applicability["sample_count"]["missing_needs_review"] == 44
    assert applicability["splits"]["present"] == 373
    assert applicability["splits"]["missing_needs_review"] == 586
    assert applicability["splits"]["not_applicable"] == 41
    assert applicability["language"]["present"] == 234
    assert applicability["language"]["missing_needs_review"] == 130
    assert applicability["commercial_use"]["present"] == 839
    assert applicability["commercial_use"]["declared_unknown"] == 161
    assert applicability["license"]["present"] == HISTORICAL_RECORD_COUNT


def test_baseline_reproducibility_pin() -> None:
    """The committed baseline stays pinned to the 1,000-record milestone, not the live tree."""
    baseline = json.loads(DEFAULT_BASELINE_JSON.read_text(encoding="utf-8"))
    reproducibility = baseline["reproducibility"]
    assert reproducibility["record_count"] == HISTORICAL_RECORD_COUNT
    assert reproducibility["dataset_catalog_digest"] == HISTORICAL_BASELINE_DIGEST
    assert reproducibility["catalog_source_commit_sha"] == HISTORICAL_CATALOG_SOURCE_COMMIT
    assert reproducibility["baseline_format_version"] == "1.1.0"
    assert reproducibility["audit_implementation_version"] == "1.1.0"
    assert "source_commit_sha" not in reproducibility
    assert "audit_methodology_version" not in reproducibility


def test_catalog_digest_is_deterministic_and_content_sensitive(tmp_path: Path) -> None:
    """Catalog digest is stable for identical inputs and changes when content changes."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    record = {"id": "fixture", "name": "Fixture"}

    (first / "fixture.json").write_text(json.dumps(record), encoding="utf-8")
    (second / "fixture.json").write_text(json.dumps(record), encoding="utf-8")
    assert compute_catalog_digest(first) == compute_catalog_digest(second)

    changed = dict(record, name="Changed")
    (second / "fixture.json").write_text(json.dumps(changed), encoding="utf-8")
    assert compute_catalog_digest(first) != compute_catalog_digest(second)


def test_markdown_completeness_is_numeric() -> None:
    """Markdown reports the actual completeness value instead of literal None%."""
    baseline = json.loads(DEFAULT_BASELINE_JSON.read_text(encoding="utf-8"))
    markdown = DEFAULT_BASELINE_MD.read_text(encoding="utf-8")
    expected = f"{baseline['metrics']['average_metadata_completeness_pct']}%"
    assert "None%" not in markdown
    assert expected in markdown


def test_markdown_distinguishes_provenance_and_sample_count_semantics() -> None:
    """Markdown separates catalog provenance from audit implementation and documents split semantics."""
    baseline = json.loads(DEFAULT_BASELINE_JSON.read_text(encoding="utf-8"))
    markdown = DEFAULT_BASELINE_MD.read_text(encoding="utf-8")
    reproducibility = baseline["reproducibility"]
    assert "Catalog Source Commit SHA" in markdown
    assert "Audit Implementation Version" in markdown
    assert f"`{reproducibility['catalog_source_commit_sha']}`" in markdown
    assert f"`{reproducibility['audit_implementation_version']}`" in markdown
    assert "do not imply a known total" in markdown
    assert "Sample-count semantics" in markdown


def test_catalog_source_commit_tracks_data_changes_not_head(tmp_path: Path) -> None:
    """Catalog provenance is the last data-changing commit, independent of later HEAD commits."""
    repo = tmp_path / "repo"
    datasets_dir = repo / "data" / "datasets"
    datasets_dir.mkdir(parents=True)
    (datasets_dir / "fixture.json").write_text('{"id": "fixture", "name": "Original"}', encoding="utf-8")

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init")
    git("config", "user.email", "test@example.org")
    git("config", "user.name", "Test User")
    git("add", ".")
    git("commit", "-m", "catalog data")
    catalog_sha = git("rev-parse", "HEAD")

    (repo / "notes.txt").write_text("unrelated audit change", encoding="utf-8")
    git("add", "notes.txt")
    git("commit", "-m", "audit implementation only")
    assert git("rev-parse", "HEAD") != catalog_sha
    assert get_catalog_source_commit_sha(datasets_dir, repo) == catalog_sha

    (datasets_dir / "fixture.json").write_text('{"id": "fixture", "name": "Changed"}', encoding="utf-8")
    git("add", "data/datasets/fixture.json")
    git("commit", "-m", "catalog data update")
    updated_catalog_sha = git("rev-parse", "HEAD")
    assert updated_catalog_sha != catalog_sha
    assert get_catalog_source_commit_sha(datasets_dir, repo) == updated_catalog_sha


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


def test_future_catalog_growth_does_not_change_historical_baseline(tmp_path: Path) -> None:
    """Auditing a catalog grown past the milestone does not rewrite the historical snapshot."""
    fixture_dir = tmp_path / "datasets"
    shutil.copytree(DEFAULT_DATASETS_DIR, fixture_dir)

    growth_record = json.loads((DEFAULT_DATASETS_DIR / "mnist.json").read_text(encoding="utf-8"))
    growth_record["id"] = "synthetic-growth-check-1001"
    (fixture_dir / "synthetic-growth-check-1001.json").write_text(
        json.dumps(growth_record), encoding="utf-8"
    )

    report, queue = run_baseline_audit(
        datasets_dir=fixture_dir,
        rules_path=DEFAULT_RULES_PATH,
        output_baseline_json=tmp_path / "baseline.json",
        output_baseline_md=tmp_path / "baseline.md",
        output_queue_json=tmp_path / "queue.json",
        output_queue_csv=tmp_path / "queue.csv",
    )

    assert report["reproducibility"]["record_count"] == HISTORICAL_RECORD_COUNT + 1
    assert report["metrics"]["total_dataset_records"] == HISTORICAL_RECORD_COUNT + 1
    assert report["reproducibility"]["dataset_catalog_digest"] != HISTORICAL_BASELINE_DIGEST
    assert len(queue) > 0

    committed = json.loads(DEFAULT_BASELINE_JSON.read_text(encoding="utf-8"))
    assert committed["reproducibility"]["record_count"] == HISTORICAL_RECORD_COUNT
    assert committed["reproducibility"]["dataset_catalog_digest"] == HISTORICAL_BASELINE_DIGEST


def test_baseline_metrics_match_existing_audit_tools(tmp_path: Path) -> None:
    """Baseline metrics reconcile with the existing metadata-quality and duplicate audits."""
    fixture_dir = tmp_path / "datasets"
    _copy_datasets(fixture_dir, ("mnist.json", "cifar-10.json", "iris.json"))
    datasets = load_datasets(fixture_dir)

    report, _ = run_baseline_audit(
        datasets_dir=fixture_dir,
        rules_path=DEFAULT_RULES_PATH,
        output_baseline_json=tmp_path / "baseline.json",
        output_baseline_md=tmp_path / "baseline.md",
        output_queue_json=tmp_path / "queue.json",
        output_queue_csv=tmp_path / "queue.csv",
    )

    metadata_quality = audit_catalog_metadata_quality(datasets)
    semantic_duplicates = audit_catalog_semantic_duplicates(datasets)
    metrics = report["metrics"]

    assert metrics["average_metadata_completeness_pct"] == metadata_quality["completeness_breakdown"]["exact_average_pct"]
    assert metrics["research_readiness"] == metadata_quality["research_readiness_summary"]
    assert metrics["licensing"] == metadata_quality["licensing_summary"]
    assert metrics["semantic_duplicate_candidate_pairs"] == len(semantic_duplicates["candidate_pairs"])
    assert metrics["confirmed_duplicates"] == semantic_duplicates["audit_metadata"].get("confirmed_duplicates", 0)


def test_applicability_rules_five_states_and_languages() -> None:
    """Verify 5-state applicability model and ISO 639-1 / ISO 639-3 / BCP 47 support."""
    rules = load_applicability_rules(DEFAULT_RULES_PATH)
    assert tuple(rules["applicability_states"]) == APPLICABILITY_STATES

    # Present
    assert classify_field_applicability({"languages": ["en", "zh-Hans", "ase"]}, "language", rules) == "present"
    # Declared unknown
    assert classify_field_applicability({"languages": ["unknown"]}, "language", rules) == "declared_unknown"
    # Unavailable from source (explicitly marked, never inferred from missing)
    assert (
        classify_field_applicability({"languages": ["unavailable_from_source"]}, "language", rules)
        == "unavailable_from_source"
    )
    # Not applicable (non-linguistic tabular dataset)
    assert (
        classify_field_applicability({"modalities": ["tabular"], "tasks": ["classification"]}, "language", rules)
        == "not_applicable"
    )
    # Missing needs review (OCR/speech/NLP/sign-language/multilingual without language)
    for task in ("ocr", "document-understanding", "sign-language", "speech", "nlp", "multilingual"):
        assert classify_field_applicability({"tasks": [task]}, "language", rules) == "missing_needs_review"

    # Language identifier validation
    assert is_valid_language_identifier("en", rules)
    assert is_valid_language_identifier("ase", rules)
    assert is_valid_language_identifier("zh-Hans", rules)
    assert is_valid_language_identifier("pt-BR", rules)
    assert not is_valid_language_identifier("12345", rules)


def test_applicability_nested_schema_paths() -> None:
    """Applicability reads canonical nested paths rather than legacy top-level aliases."""
    rules = load_applicability_rules(DEFAULT_RULES_PATH)

    complete = {
        "citation": {"doi": "10.1234/example", "paper_title": "Paper", "paper_url": "https://example.org/paper"},
        "sample_count": {
            "total": 100,
            "splits": {"train": 80, "test": 20},
            "unit": "images",
            "status": "verified",
        },
        "languages": ["en"],
        "license": {"commercial_use": "allowed"},
    }
    assert classify_field_applicability(complete, "doi", rules) == "present"
    assert classify_field_applicability(complete, "sample_count", rules) == "present"
    assert classify_field_applicability(complete, "splits", rules) == "present"
    assert classify_field_applicability(complete, "language", rules) == "present"
    assert classify_field_applicability(complete, "commercial_use", rules) == "present"

    assert classify_field_applicability({"citation": {"paper_title": "Paper"}}, "doi", rules) == "missing_needs_review"
    assert classify_field_applicability({}, "doi", rules) == "not_applicable"
    assert classify_field_applicability({"citation": {"doi": "unknown"}}, "doi", rules) == "declared_unknown"

    assert (
        classify_field_applicability({"sample_count": {"status": "unknown"}}, "sample_count", rules)
        == "declared_unknown"
    )
    assert (
        classify_field_applicability({"sample_count": {"status": "verified", "unit": "images"}}, "sample_count", rules)
        == "missing_needs_review"
    )
    assert classify_field_applicability({}, "sample_count", rules) == "missing_needs_review"

    # Split-only records do not imply a known total; split availability is tracked separately.
    partial_unknown = {"sample_count": {"status": "unknown", "splits": {"train": 8}}}
    assert classify_field_applicability(partial_unknown, "sample_count", rules) == "declared_unknown"
    assert classify_field_applicability(partial_unknown, "splits", rules) == "present"
    partial_verified = {"sample_count": {"status": "verified", "splits": {"train": 8}}}
    assert classify_field_applicability(partial_verified, "sample_count", rules) == "missing_needs_review"
    assert classify_field_applicability(partial_verified, "splits", rules) == "present"

    assert classify_field_applicability({}, "splits", rules) == "not_applicable"
    assert classify_field_applicability({"sample_count": {"total": 10}}, "splits", rules) == "missing_needs_review"
    assert (
        classify_field_applicability({"sample_count": {"total": 10, "splits": {}}}, "splits", rules)
        == "missing_needs_review"
    )

    assert classify_field_applicability({"license": {"commercial_use": "unknown"}}, "commercial_use", rules) == "declared_unknown"
    assert classify_field_applicability({"license": {}}, "commercial_use", rules) == "missing_needs_review"

    # Path resolution is schema-oriented and does not read legacy aliases.
    assert resolve_record_path({"citation": {"doi": "10.1234/example"}}, ("citation", "doi")) == "10.1234/example"
    assert resolve_record_path({"doi": "10.1234/example"}, ("citation", "doi")) is None


@pytest.mark.parametrize(
    "path",
    list(APPLICABILITY_FIELD_PATHS.values()) + list(EVIDENCE_URL_PATHS),
    ids=lambda path: ".".join(path),
)
def test_metadata_paths_exist_in_schema(path: tuple[str, ...]) -> None:
    """Every applicability and evidence path used by the audit exists in the canonical schema."""
    schema = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    assert _schema_has_path(schema, path), f"Missing schema path: {'.'.join(path)}"


def test_evidence_references_use_actual_schema_fields(tmp_path: Path) -> None:
    """Review evidence is assembled from real schema URL fields and never invented."""
    fixture_dir = tmp_path / "datasets"
    fixture_dir.mkdir()
    record = {
        "id": "evidence-test",
        "homepage_url": "https://example.org/home",
        "publisher": {"name": "Example Publisher", "type": "academic", "url": "https://example.org/publisher"},
        "license": {
            "status": "unknown",
            "name": "Unknown License",
            "url": "https://example.org/license",
            "commercial_use": "unknown",
        },
        "source_references": [
            {"title": "Documentation", "url": "https://example.org/docs", "type": "documentation"},
        ],
        "citation": {"paper_title": "Paper", "paper_url": "https://example.org/paper"},
        "verification": {"status": "provisional"},
        "modalities": ["tabular"],
        "tasks": ["classification"],
        "tags": ["fixture"],
        "languages": ["en"],
    }
    (fixture_dir / "evidence-test.json").write_text(json.dumps(record), encoding="utf-8")

    _, queue = run_baseline_audit(
        datasets_dir=fixture_dir,
        rules_path=DEFAULT_RULES_PATH,
        output_baseline_json=tmp_path / "baseline.json",
        output_baseline_md=tmp_path / "baseline.md",
        output_queue_json=tmp_path / "queue.json",
        output_queue_csv=tmp_path / "queue.csv",
    )

    expected = {
        "https://example.org/home",
        "https://example.org/publisher",
        "https://example.org/license",
        "https://example.org/docs",
        "https://example.org/paper",
    }
    assert set(extract_evidence_references(record)) == expected
    license_findings = [item for item in queue if item["issue_type"] == "license_review"]
    assert len(license_findings) == 1
    assert set(license_findings[0]["evidence_references"]) == expected
    for item in queue:
        assert set(item["evidence_references"]) <= expected


def test_committed_queue_evidence_is_populated_with_http_references() -> None:
    """The corrected milestone queue has no empty evidence and contains only HTTP(S) references."""
    queue = json.loads(DEFAULT_QUEUE_JSON.read_text(encoding="utf-8"))
    findings = queue["findings"]
    assert len(findings) == queue["total_findings"]
    assert all(item["evidence_references"] for item in findings)
    assert all(
        url.startswith(("http://", "https://"))
        for item in findings
        for url in item["evidence_references"]
    )


def test_committed_queue_affected_fields_are_schema_paths() -> None:
    """Every queue affected_field resolves to a canonical schema field path."""
    schema = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    findings = json.loads(DEFAULT_QUEUE_JSON.read_text(encoding="utf-8"))["findings"]
    for item in findings:
        path = tuple(str(item["affected_field"]).split("."))
        assert _schema_has_path(schema, path), f"Invalid affected_field: {item['affected_field']}"


def test_queue_json_csv_equivalence() -> None:
    """Review-queue JSON and CSV contain equivalent rows and evidence references."""
    queue = json.loads(DEFAULT_QUEUE_JSON.read_text(encoding="utf-8"))
    findings = queue["findings"]
    with DEFAULT_QUEUE_CSV.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == len(findings)
    for row, item in zip(rows, findings):
        for key in ("dataset_id", "issue_type", "affected_field", "review_reason", "priority", "recommended_action"):
            assert row[key] == str(item[key])
        if item["current_value"] is None:
            assert row["current_value"] == ""
        elif isinstance(item["current_value"], str):
            assert row["current_value"] == item["current_value"]
        else:
            assert ast.literal_eval(row["current_value"]) == item["current_value"]
        assert row["evidence_references"] == ";".join(item["evidence_references"])


def test_ambiguous_and_invalid_metadata(tmp_path: Path) -> None:
    """Ambiguous, incomplete, or invalid metadata is flagged in the review queue without crashing."""
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    sample = {
        "id": "test-ambiguous-ds",
        "license": {"status": "unknown", "name": "Unknown"},
        "tasks": ["ocr"],
        "languages": ["invalid_lang_code_999"],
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
    provisional = next(item for item in queue if item["issue_type"] == "provisional_verification")
    assert provisional["affected_field"] == "verification.status"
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
    for item in findings:
        assert item["evidence_references"] == sorted(set(item["evidence_references"]))


def test_source_url_extraction_matches_monitor(tmp_path: Path) -> None:
    """Evidence URL extraction matches the canonical source-link monitor extraction."""
    fixture_dir = tmp_path / "datasets"
    _copy_datasets(fixture_dir, ("mnist.json", "cifar-10.json", "iris.json"))
    datasets = load_datasets(fixture_dir)
    refs = extract_dataset_urls(fixture_dir)
    assert extract_unique_source_urls(datasets) == {ref.url for ref in refs}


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
    cu_findings = [f for f in queue if f["issue_type"] == "commercial_use_review"]
    assert {f["dataset_id"] for f in cu_findings} == {"ds-unknown", "ds-conditional"}
    assert {f["affected_field"] for f in cu_findings} == {"license.commercial_use"}
    cit_ids = {f["dataset_id"] for f in queue if f["issue_type"] == "citation_review"}
    assert cit_ids == {"ds-unknown"}
