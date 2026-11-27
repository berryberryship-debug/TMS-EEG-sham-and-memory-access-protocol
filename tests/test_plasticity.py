import numpy as np
import pandas as pd
import pytest

from src.plasticity import validate_manipulation


def make_dataframe(control_values, perturbed_values):
    rows = []

    for participant, value in enumerate(control_values, start=1):
        rows.append({
            "participant": f"p{participant}",
            "plasticity": "plasticity_control",
            "plasticity_index": value,
        })

    for participant, value in enumerate(perturbed_values, start=1):
        rows.append({
            "participant": f"p{participant}",
            "plasticity": "plasticity_perturbed",
            "plasticity_index": value,
        })

    return pd.DataFrame(rows)


def test_missing_required_column_raises_error():
    df = pd.DataFrame({
        "participant": ["p1"],
        "plasticity": ["plasticity_control"],
    })

    with pytest.raises(ValueError, match="Colonnes manquantes"):
        validate_manipulation(df, min_effect=0.5)


def test_missing_group_raises_error():
    df = pd.DataFrame({
        "participant": ["p1", "p1"],
        "plasticity": ["plasticity_control", "other_group"],
        "plasticity_index": [1.0, 0.4],
    })

    with pytest.raises(ValueError, match="Groupe manquant"):
        validate_manipulation(df, min_effect=0.5)


def test_min_effect_is_required():
    df = make_dataframe([1.0, 1.2, 0.8], [0.4, 0.5, 0.2])

    with pytest.raises(ValueError, match="seuil d'effet"):
        validate_manipulation(df)


def test_incomplete_participant_is_excluded():
    df = pd.DataFrame({
        "participant": ["p1", "p1", "p2", "p2", "p3"],
        "plasticity": [
            "plasticity_control",
            "plasticity_perturbed",
            "plasticity_control",
            "plasticity_perturbed",
            "plasticity_control",
        ],
        "plasticity_index": [1.0, 0.4, 1.2, 0.5, 0.9],
    })

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="raw_mean_difference",
        expected_direction="control_gt_perturbed",
    )

    assert result["n"] == 2
    assert result["n_excluded_missing"] == 1
    assert result["excluded_participants"] == ["p3"]
    assert np.isclose(
        result["difference_moyenne_control_minus_perturbed"], 0.65
    )


def test_nan_value_causes_incomplete_pair_to_be_excluded():
    df = pd.DataFrame({
        "participant": ["p1", "p1", "p2", "p2", "p3", "p3"],
        "plasticity": [
            "plasticity_control",
            "plasticity_perturbed",
        ] * 3,
        "plasticity_index": [1.0, 0.4, 1.2, np.nan, 0.8, 0.2],
    })

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="raw_mean_difference",
        expected_direction="control_gt_perturbed",
    )

    assert result["n"] == 2
    assert result["excluded_participants"] == ["p2"]
    assert np.isfinite(result["difference_moyenne_control_minus_perturbed"])


def test_all_incomplete_pairs_raise_error():
    df = pd.DataFrame({
        "participant": ["p1", "p2"],
        "plasticity": ["plasticity_control", "plasticity_perturbed"],
        "plasticity_index": [1.0, 0.4],
    })

    with pytest.raises(ValueError, match="Au moins deux participants complets"):
        validate_manipulation(df, min_effect=0.5)


def test_expected_direction_control_greater_than_perturbed():
    df = make_dataframe([1.0, 1.2, 0.8], [0.4, 0.5, 0.2])

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="cohen_dz",
        expected_direction="control_gt_perturbed",
    )

    assert result["effect_value"] > 0
    assert result["valide"] is True


def test_expected_direction_perturbed_greater_than_control():
    df = make_dataframe([0.4, 0.5, 0.2], [1.0, 1.2, 0.8])

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="cohen_dz",
        expected_direction="perturbed_gt_control",
    )

    assert result["effect_value"] < 0
    assert result["valide"] is True


def test_wrong_expected_direction_fails_validation():
    df = make_dataframe([1.0, 1.2, 0.8], [0.4, 0.5, 0.2])

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="cohen_dz",
        expected_direction="perturbed_gt_control",
    )

    assert result["valide"] is False


def test_two_sided_effect_uses_absolute_effect():
    df = make_dataframe([1.0, 1.2, 0.8], [0.4, 0.5, 0.2])

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="cohen_dz",
        expected_direction="two_sided",
    )

    assert abs(result["effect_value"]) >= 0.5
    assert result["valide"] is True


def test_small_effect_below_threshold_is_not_valid():
    df = make_dataframe([1.0, 0.9, 1.1, 1.0], [0.9, 1.0, 1.0, 1.1])

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="cohen_dz",
        expected_direction="control_gt_perturbed",
    )

    assert result["valide"] is False
