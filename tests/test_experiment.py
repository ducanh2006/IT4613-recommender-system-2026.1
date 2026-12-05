from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

from backend.app.recommender import experiment
from evaluation.splits import build_split
from tests.conftest import make_dataset

GOLDEN = Path(__file__).parent / "fixtures" / "split_golden.json"


def _hash_frame(frame) -> str:
    rows = sorted(
        (str(row.user_id), str(row.item_id), float(row.rating), int(row.timestamp))
        for row in frame.itertuples(index=False)
    )
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_split_kwargs_match_build_split_signature():
    signature = inspect.signature(build_split)
    for name in ("min_user_ratings", "min_item_ratings", "seed", "cold_user_ratio"):
        assert signature.parameters[name].default == experiment.SPLIT_KWARGS[name]
    assert signature.parameters["protocol"].default is inspect.Parameter.empty


def test_split_kwargs_reproduce_golden_fingerprint():
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    dataset = make_dataset(
        golden["dataset"]["n_users"],
        golden["dataset"]["n_items"],
        golden["dataset"]["ratings_per_user"],
        seed=golden["dataset"]["seed"],
    )
    split = build_split(dataset, **experiment.split_kwargs())
    assert _hash_frame(split.train.ratings) == golden["train"]
    assert _hash_frame(split.validation.ratings) == golden["validation"]
    assert _hash_frame(split.test.ratings) == golden["test"]


def test_split_kwargs_returns_a_copy():
    first = experiment.split_kwargs()
    first["seed"] = 0
    assert experiment.split_kwargs()["seed"] == 42


def test_run_id_format_and_uniqueness():
    first = experiment.new_run_id()
    second = experiment.new_run_id()
    assert first != second
    assert len(first.split("-")) == 2
    assert first.split("-")[0].startswith("20")
    assert len(first.split("-")[1]) == 8
