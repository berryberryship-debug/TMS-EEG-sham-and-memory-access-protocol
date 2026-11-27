import numpy as np
import pandas as pd

from src.analysis import fit_memory_model


def test_missing_columns_raise_error():
    df = pd.DataFrame({"participant": [1]})

    try:
        fit_memory_model(df)
    except ValueError as error:
        assert "Colonnes manquantes" in str(error)
    else:
        raise AssertionError("L'erreur attendue n'a pas été levée.")


def test_model_runs_on_demo_data():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "participant": rng.integers(1, 6, 100),
        "history": rng.choice(["A", "B"], 100),
        "support": rng.choice(["S0", "S1"], 100),
        "access": rng.choice(["none", "tms", "ping"], 100),
        "delay": rng.uniform(0.5, 3.0, 100),
        "outcome": rng.normal(size=100),
    })

    result = fit_memory_model(df)
    assert result.converged
