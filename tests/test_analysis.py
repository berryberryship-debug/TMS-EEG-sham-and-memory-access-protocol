import numpy as np
import pandas as pd

from src.accessibility import accessibility_report
from src.analysis import fit_memory_model, fit_primary_model
from src.plasticity import compare_plasticity, delta_post


def test_missing_columns_raise_error():
    df = pd.DataFrame({"participant": [1]})

    try:
        fit_memory_model(df)
    except ValueError as error:
        assert "Colonnes manquantes" in str(error)
    else:
        raise AssertionError("L'erreur attendue n'a pas été levée.")


def test_primary_model_requires_columns():
    df = pd.DataFrame({"participant": [1]})

    try:
        fit_primary_model(df)
    except ValueError as error:
        assert "Colonnes manquantes" in str(error)
    else:
        raise AssertionError("L'erreur attendue n'a pas été levée.")


def test_accessibility_report_runs():
    rng = np.random.default_rng(0)
    labels = np.array([0, 1] * 40)
    pre = rng.normal(size=(80, 5))
    post = rng.normal(size=(80, 5)) + labels[:, None] * 1.5

    report = accessibility_report(pre, post, labels, n_permutations=20)

    assert report["decodage_post_ping"] > report["decodage_pre_ping"]


def test_plasticity_comparison_runs():
    rng = np.random.default_rng(1)
    rows = []

    for participant in range(1, 13):
        for plasticity in ["plasticity_control", "plasticity_perturbed"]:
            for contenu in ["A", "B"]:
                base = 0.8 if plasticity == "plasticity_control" else 0.1
                shift = base if contenu == "A" else 0.0

                for _ in range(10):
                    rows.append({
                        "participant": participant,
                        "plasticity": plasticity,
                        "contenu": contenu,
                        "outcome": shift + rng.normal(0, 1),
                    })

    result = compare_plasticity(delta_post(pd.DataFrame(rows)))

    assert result["n"] == 12
    assert result["delta_control"] > result["delta_perturbed"]
