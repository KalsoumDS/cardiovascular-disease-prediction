"""Tests unitaires du prétraitement cardiovasculaire."""
import numpy as np
import pandas as pd

from src.data_preprocessing import preprocess_data, split_data


def _make_df(n=60):
    rng = np.random.RandomState(42)
    return pd.DataFrame({
        "age": rng.randint(30, 80, n),
        "sex": rng.randint(0, 2, n),
        "chest pain type": rng.randint(1, 5, n),
        "resting bp s": rng.randint(100, 160, n),
        "cholesterol": rng.randint(150, 320, n),
        "fasting blood sugar": rng.randint(0, 2, n),
        "resting ecg": rng.randint(0, 3, n),
        "max heart rate": rng.randint(60, 200, n),
        "exercise angina": rng.randint(0, 2, n),
        "oldpeak": rng.rand(n) * 5,
        "ST slope": rng.randint(1, 4, n),
        "target": rng.randint(0, 2, n),
    })


def test_preprocess_creates_all_dummy_categories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()
    df = _make_df()
    out = preprocess_data(df, is_training=True)
    # Les 3 colonnes catégorielles sont encodées en dummies complets
    assert "chest pain type" not in out.columns
    for cat in [1, 2, 3, 4]:
        assert f"chest pain type_{cat}" in out.columns
    for cat in [0, 1, 2]:
        assert f"resting ecg_{cat}" in out.columns
    for cat in [1, 2, 3]:
        assert f"ST slope_{cat}" in out.columns


def test_preprocess_normalizes_numerics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()
    df = _make_df()
    out = preprocess_data(df, is_training=True)
    # Après StandardScaler, moyenne ~0 et std ~1 sur les colonnes numériques
    for col in ["age", "cholesterol"]:
        assert abs(out[col].mean()) < 0.2
        assert abs(out[col].std() - 1.0) < 0.2


def test_split_data_shapes():
    df = _make_df(100)
    X_train, X_test, y_train, y_test = split_data(df, target_col="target", test_size=0.2)
    assert len(X_train) == 80
    assert len(X_test) == 20
    assert "target" not in X_train.columns
    assert len(y_train) + len(y_test) == 100
