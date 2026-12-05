from __future__ import annotations

import pandas as pd

from evaluation.hybrid_report import (
    METRICS_COLUMNS,
    METRICS_ROWS,
    REPORT_SECTIONS,
    build_hybrid_report,
)


def _metrics():
    rows = []
    for index, model in enumerate(METRICS_ROWS):
        rows.append(
            {
                "model": model,
                "ndcg@10": 0.1 + index / 100,
                "recall@10": 0.2,
                "hit@10": 0.3,
                "coverage": 0.4,
                "diversity": 0.5,
                "novelty": 0.6,
                "n_users": 10.0,
                "run_id": "run-1",
            }
        )
    return pd.DataFrame(rows).loc[:, METRICS_COLUMNS]


def test_report_contains_all_sections_and_rows():
    report = build_hybrid_report(
        _metrics(),
        beta_payload={"beta_cf": 0.5, "beta_seq": 0.3, "beta_cb": 0.2, "val_ndcg@10": 0.12},
        strongest="lightgcn",
        delta=0.01,
        ci_low=-0.01,
        ci_high=0.03,
        p_values={"lightgcn": (0.01, 0.02)},
        coldstart=None,
        run_id="run-1",
    )
    for section in REPORT_SECTIONS:
        assert f"## {section}" in report
    for model in METRICS_ROWS:
        assert model in report
    assert "Cold-start was skipped" in report
    assert "not a measure of the Tier-3 blend quality" not in report


def test_report_marks_cold_metrics_as_not_blend_quality():
    frame = pd.DataFrame(
        [
            {
                "k_history": 0,
                "model": "hybrid_3tier",
                "ndcg@10": 0.0,
                "hit@10": 0.0,
                "path": "cold_kb",
            }
        ]
    )
    report = build_hybrid_report(
        _metrics(),
        beta_payload={},
        strongest="lightgcn",
        delta=0.0,
        ci_low=0.0,
        ci_high=0.0,
        p_values={},
        coldstart=frame,
        run_id="run-1",
    )
    assert "not a measure of the Tier-3 blend quality" in report
    assert "routing_branch_hit_rate" in report
