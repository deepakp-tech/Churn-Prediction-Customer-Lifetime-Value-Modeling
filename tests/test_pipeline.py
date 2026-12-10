"""End-to-end tests: a tiny Excel file goes through the cache and the pipeline."""
import hashlib
from pathlib import Path

import pandas as pd
import pytest
import yaml
from conftest import SHEETS, TEST_CONFIG, line, make_raw

from retention import data
from retention.pipeline import run


def write_tiny_excel(path: Path, extra_row: bool = False) -> None:
    """Two sheets with one shared day, like the real file."""
    rows = [
        line("1", "10001", 2, 5.0, "2010-11-30 10:00"),
        line("2", "10002", 1, 3.0, "2010-12-02 10:00"),
        line("C3", "10001", -1, 5.0, "2010-12-02 11:00"),
        line("2", "10002", 1, 3.0, "2010-12-02 10:00", sheet="S2"),
        line("C3", "10001", -1, 5.0, "2010-12-02 11:00", sheet="S2"),
        line("4", "10003", 4, 2.5, "2010-12-12 10:00", sheet="S2"),
        line("5", "10003", 1, 2.5, "2010-12-12 10:00", customer=None, sheet="S2"),
    ]
    if extra_row:
        rows.append(line("6", "10004", 1, 1.0, "2010-12-13 10:00", sheet="S2"))
    raw = make_raw(rows).drop(columns=["source_row"])
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet in SHEETS:
            part = raw[raw["source_sheet"] == sheet].drop(columns=["source_sheet"])
            part.to_excel(writer, sheet_name=sheet, index=False)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A throwaway project folder with a config file and a tiny raw Excel file."""
    (tmp_path / "data" / "raw").mkdir(parents=True)
    write_tiny_excel(tmp_path / "data" / "raw" / "tiny.xlsx")
    config = {
        "paths": {
            "raw_xlsx": "data/raw/tiny.xlsx",
            "cache_dir": "data/cache",
            "clean_dir": "data/clean",
            "reports_dir": "reports",
            "data_quality_doc": "docs/DATA_QUALITY.md",
        },
        **TEST_CONFIG,
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return tmp_path


def output_hashes(project: Path) -> dict[str, str]:
    """SHA-256 of every file the pipeline writes."""
    files = [
        project / "data" / "clean" / "transactions.parquet",
        project / "docs" / "DATA_QUALITY.md",
    ]
    files += sorted((project / "reports").iterdir())
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def test_pipeline_runs_end_to_end(project):
    outcome = run(project / "config.yaml", churn=False)
    tx = pd.read_parquet(project / "data" / "clean" / "transactions.parquet")
    assert sorted(tx["invoice"]) == ["1", "2", "4", "C3"]
    assert outcome["steps"].set_index("step").loc["Remove sheet overlap", "rows_removed"] == 2
    assert "# Data quality" in (project / "docs" / "DATA_QUALITY.md").read_text(encoding="utf-8")


def test_running_twice_gives_identical_output(project):
    run(project / "config.yaml", churn=False)
    first = output_hashes(project)
    run(project / "config.yaml", churn=False)
    assert output_hashes(project) == first


def test_cache_is_reused_then_rebuilt_when_raw_file_changes(project):
    assert run(project / "config.yaml", churn=False)["cache_hit"] is False
    assert run(project / "config.yaml", churn=False)["cache_hit"] is True
    write_tiny_excel(project / "data" / "raw" / "tiny.xlsx", extra_row=True)
    assert run(project / "config.yaml", churn=False)["cache_hit"] is False
    tx = pd.read_parquet(project / "data" / "clean" / "transactions.parquet")
    assert "6" in set(tx["invoice"])


def test_cache_is_rebuilt_when_loading_code_changes(project, monkeypatch):
    run(project / "config.yaml", churn=False)
    monkeypatch.setattr(data, "loader_fingerprint", lambda: "loading code changed")
    assert run(project / "config.yaml", churn=False)["cache_hit"] is False
