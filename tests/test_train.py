"""Tests for the training pipeline, the sample dataset and predict.py."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.train_model import (build_metrics_payload, build_pipeline,
                               evaluate_model, load_data, main, predict,
                               preprocess_data, save_metrics, save_model,
                               split_data)
from predict import predict_news

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "dataset" / "sample_news.csv"


@pytest.fixture(scope="module")
def sample_df():
    return pd.read_csv(SAMPLE_CSV)


def test_sample_csv_loads_with_both_labels(sample_df):
    assert list(sample_df.columns) == ["title", "text", "label"]
    assert len(sample_df) == 40
    assert set(sample_df["label"].unique()) == {"FAKE", "REAL"}
    assert sample_df["label"].value_counts().to_dict() == {"FAKE": 20, "REAL": 20}


def test_load_data_returns_none_for_missing_file():
    assert load_data(os.path.join("no-such-dir", "news.csv")) is None


def test_preprocess_maps_labels_and_combines_text():
    df = pd.DataFrame([
        {"title": "Real headline", "text": "Some real body text.", "label": "REAL"},
        {"title": "Fake headline", "text": "Some fake body text.", "label": "FAKE"},
    ])
    out = preprocess_data(df)
    assert list(out.columns) == ["content", "label"]
    assert out["label"].tolist() == [0, 1]
    assert out["content"].iloc[0] == "Real headline Some real body text."


def test_preprocess_drops_missing_and_unknown_labels():
    df = pd.DataFrame([
        {"title": "Ok", "text": "Body.", "label": "REAL"},
        {"title": None, "text": "Body.", "label": "FAKE"},
        {"title": "Weird", "text": "Body.", "label": "MAYBE"},
    ])
    out = preprocess_data(df)
    assert len(out) == 1
    assert out["label"].tolist() == [0]


def test_split_is_stratified(sample_df):
    df = preprocess_data(sample_df)
    _, _, y_train, y_test = split_data(df["content"].values, df["label"].values)
    assert abs(y_train.mean() - 0.5) < 0.01
    assert abs(y_test.mean() - 0.5) < 0.01


def test_build_pipeline_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model type"):
        build_pipeline("bert")


def test_pipeline_trains_and_predicts_on_sample(sample_df):
    df = preprocess_data(sample_df)
    X_train, X_test, y_train, y_test = split_data(df["content"].values, df["label"].values)
    # min_df=1, as --sample training does: with only 32 training rows the
    # default min_df=5 leaves almost no features.
    pipe = build_pipeline("passive_aggressive", min_df=1)
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    assert set(preds.tolist()) <= {0, 1}
    # The sample classes use very different wording, so a trained model
    # should do far better than chance on it.
    metrics = evaluate_model(pipe, X_test, y_test)
    assert metrics["accuracy"] >= 0.75


def test_predict_returns_label_and_margin(sample_df):
    df = preprocess_data(sample_df)
    pipe = build_pipeline("passive_aggressive")
    pipe.fit(df["content"].values, df["label"].values)
    label, score = predict(pipe, "Scientists confirm drinking cola cures cancer in 48 hours")
    assert label in {"FAKE", "REAL"}
    assert isinstance(score, float)


def test_save_and_load_roundtrip(sample_df, tmp_path):
    from model import train_model as tm

    df = preprocess_data(sample_df)
    pipe = build_pipeline("naive_bayes")
    pipe.fit(df["content"].values, df["label"].values)
    tm.MODEL_DIR = str(tmp_path)
    path = save_model(pipe, "roundtrip_model.pkl")
    assert os.path.exists(path)
    import joblib
    reloaded = joblib.load(path)
    assert reloaded.predict(["City council approves budget for road repairs"])[0] in (0, 1)


class _FakeModel:
    def __init__(self, prediction=1):
        self.prediction = prediction
        self.named_steps = {"clf": self}

    def predict(self, _texts):
        return [self.prediction]

    def decision_function(self, _texts):
        return [2.0]


def test_predict_news_returns_label_and_score():
    label, score = predict_news(_FakeModel(prediction=1), "some text")
    assert label == "FAKE"
    assert score == pytest.approx(2.0)
    label, _ = predict_news(_FakeModel(prediction=0), "some text")
    assert label == "REAL"


def _fake_results():
    import numpy as np

    return {
        "passive_aggressive": {
            "accuracy": 0.875, "precision": 0.8, "recall": 1.0,
            "f1": 0.8889, "confusion_matrix": np.array([[3, 1], [0, 4]]),
        },
        "naive_bayes": {
            "accuracy": 1.0, "precision": 1.0, "recall": 1.0,
            "f1": 1.0, "confusion_matrix": np.array([[4, 0], [0, 4]]),
        },
    }


def test_metrics_payload_labels_sample_runs_sample_only():
    payload = build_metrics_payload(
        _fake_results(), sample=True, dataset_path="dataset/sample_news.csv",
        dataset_rows=40, train_rows=32, test_rows=8,
    )
    assert payload["mode"] == "sample"
    assert payload["sample_only"] is True
    assert "SAMPLE ONLY" in payload["disclaimer"]
    assert payload["dataset"] == {
        "file": "sample_news.csv", "rows": 40,
        "train_rows": 32, "test_rows": 8,
    }
    assert payload["split"] == {
        "test_size": 0.2, "random_state": 42, "stratify": True,
    }
    assert payload["best_model_by_f1"] == "naive_bayes"
    # Confusion matrices must be JSON-serialisable lists, not ndarrays.
    assert payload["models"]["naive_bayes"]["confusion_matrix"] == [[4, 0], [0, 4]]
    json.dumps(payload)


def test_metrics_payload_full_run_is_not_sample_only():
    payload = build_metrics_payload(
        _fake_results(), sample=False, dataset_path="dataset/news.csv",
        dataset_rows=44898, train_rows=35918, test_rows=8980,
    )
    assert payload["mode"] == "full"
    assert payload["sample_only"] is False
    assert payload["reproduce_with"] == "python model/train_model.py"


def test_save_metrics_writes_json(tmp_path):
    payload = build_metrics_payload(
        _fake_results(), sample=True, dataset_path="sample_news.csv",
        dataset_rows=40, train_rows=32, test_rows=8,
    )
    out = tmp_path / "metrics_sample.json"
    assert save_metrics(payload, str(out)) == str(out)
    assert json.loads(out.read_text(encoding="utf-8")) == payload


def test_main_sample_run_writes_sample_metrics_json(tmp_path, monkeypatch):
    from model import train_model as tm

    # Keep generated model pickles out of the repo during the test.
    monkeypatch.setattr(tm, "MODEL_DIR", str(tmp_path))
    metrics_out = tmp_path / "metrics_sample.json"
    payload = main(["--sample", "--metrics-output", str(metrics_out)])

    assert payload is not None
    on_disk = json.loads(metrics_out.read_text(encoding="utf-8"))
    assert on_disk == payload
    assert on_disk["sample_only"] is True
    assert on_disk["dataset"]["rows"] == 40
    assert on_disk["dataset"]["train_rows"] == 32
    assert on_disk["dataset"]["test_rows"] == 8
    assert set(on_disk["models"]) == {
        "passive_aggressive", "logistic_regression", "naive_bayes",
    }
    for metrics in on_disk["models"].values():
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert len(metrics["confusion_matrix"]) == 2
        assert all(len(row) == 2 for row in metrics["confusion_matrix"])
    assert on_disk["best_model_by_f1"] in on_disk["models"]
