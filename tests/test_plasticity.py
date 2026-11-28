
import numpy as np
import pandas as pd
import pytest

import plasticity_v13_1

from plasticity_v13_1 import (
    compare_plasticity,
    delta_post,
    prepare_paired_data,
    validate_manipulation,
    _bootstrap_effect_ci,
)


assert plasticity_v13_1.__version__ == "13.1"


C = "plasticity_control"
P = "plasticity_perturbed"


# ============================================================
# DONNÉES DE TEST
# ============================================================

def make_dataframe(control_values, perturbed_values):
    rows = []

    for participant, value in enumerate(control_values, start=1):
        rows.append({
            "participant": f"p{participant}",
            "plasticity": C,
            "plasticity_index": value,
        })

    for participant, value in enumerate(perturbed_values, start=1):
        rows.append({
            "participant": f"p{participant}",
            "plasticity": P,
            "plasticity_index": value,
        })

    return pd.DataFrame(rows)


def make_trials():
    rows = []

    data = {
        "p1": {
            C: [1.0, 1.2, 1.1],
            P: [0.4, 0.5, 0.3],
        },
        "p2": {
            C: [1.3, np.nan, 1.1],
            P: [0.6, 0.5, 0.4],
        },
        "p3": {
            C: [0.9, 1.0, 1.1],
            P: [0.1, 0.2, 0.3],
        },
    }

    for participant, groups in data.items():
        for group, values in groups.items():
            for value in values:
                rows.append({
                    "participant": participant,
                    "plasticity": group,
                    "plasticity_index": value,
                })

    return pd.DataFrame(rows)


# ============================================================
# IMPORTATION ET VERSION
# ============================================================

def test_correct_module_is_imported():
    assert plasticity_v13_1.__version__ == "13.1"

    assert plasticity_v13_1.__file__.endswith(
        "plasticity_v13_1.py"
    )


# ============================================================
# VALIDATION DES COLONNES ET CONDITIONS
# ============================================================

def test_missing_required_column_raises_error():
    df = pd.DataFrame({
        "participant": ["p1"],
        "plasticity": [C],
    })

    with pytest.raises(
        ValueError,
        match="Colonnes manquantes",
    ):
        validate_manipulation(
            df,
            min_effect=0.5,
        )


def test_unknown_group_raises_error():
    df = pd.DataFrame({
        "participant": ["p1", "p1"],
        "plasticity": [C, "other_group"],
        "plasticity_index": [1.0, 0.4],
    })

    with pytest.raises(
        ValueError,
        match="Conditions non reconnues",
    ):
        validate_manipulation(
            df,
            min_effect=0.5,
        )


def test_absent_expected_group_raises_error():
    df = pd.DataFrame({
        "participant": ["p1", "p2"],
        "plasticity": [C, C],
        "plasticity_index": [1.0, 0.9],
    })

    with pytest.raises(
        ValueError,
        match="Groupe",
    ):
        validate_manipulation(
            df,
            min_effect=0.5,
        )


def test_min_effect_is_required():
    df = make_dataframe(
        [1.0, 1.2, 0.8],
        [0.4, 0.5, 0.2],
    )

    with pytest.raises(
        ValueError,
        match="seuil d'effet",
    ):
        validate_manipulation(df)


# ============================================================
# VALIDATION DES PARAMÈTRES
# ============================================================

@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        0,
        -0.1,
        1,
        np.nan,
        np.inf,
        -np.inf,
        "0.95",
        None,
    ],
)
def test_invalid_ci_level_raises_error(value):
    df = make_dataframe(
        [1.0, 1.2, 0.8],
        [0.4, 0.5, 0.2],
    )

    with pytest.raises(
        ValueError,
        match="ci_level",
    ):
        validate_manipulation(
            df,
            min_effect=0.5,
            ci_level=value,
        )


@pytest.mark.parametrize(
    "seed",
    [
        True,
        False,
        np.bool_(True),
        1.5,
        -1,
        "42",
        None,
    ],
)
def test_invalid_seed_raises_error(seed):
    df = make_dataframe(
        [1.0, 1.2, 0.8],
        [0.4, 0.5, 0.2],
    )

    with pytest.raises(
        ValueError,
        match="seed",
    ):
        validate_manipulation(
            df,
            min_effect=0.5,
            seed=seed,
        )


@pytest.mark.parametrize(
    "n_bootstrap",
    [
        True,
        False,
        999,
        1.5,
        "5000",
        None,
    ],
)
def test_invalid_n_bootstrap_raises_error(n_bootstrap):
    df = make_dataframe(
        [1.0, 1.2, 0.8],
        [0.4, 0.5, 0.2],
    )

    with pytest.raises(
        ValueError,
        match="n_bootstrap",
    ):
        validate_manipulation(
            df,
            min_effect=0.5,
            n_bootstrap=n_bootstrap,
        )


@pytest.mark.parametrize(
    "min_effect",
    [
        True,
        False,
        0,
        -0.5,
        np.nan,
        np.inf,
        -np.inf,
        "0.5",
    ],
)
def test_invalid_min_effect_raises_error(min_effect):
    df = make_dataframe(
        [1.0, 1.2, 0.8],
        [0.4, 0.5, 0.2],
    )

    with pytest.raises(
        ValueError,
        match="min_effect",
    ):
        validate_manipulation(
            df,
            min_effect=min_effect,
        )


def test_invalid_nan_policy_raises_error():
    df = make_dataframe(
        [1.0, 1.2, 0.8],
        [0.4, 0.5, 0.2],
    )

    with pytest.raises(
        ValueError,
        match="nan_policy",
    ):
        validate_manipulation(
            df,
            min_effect=0.5,
            nan_policy="autre",
        )


def test_invalid_min_valid_raises_error():
    df = make_dataframe(
        [1.0, 1.2, 0.8],
        [0.4, 0.5, 0.2],
    )

    with pytest.raises(
        ValueError,
        match="min_valid_per_condition",
    ):
        validate_manipulation(
            df,
            min_effect=0.5,
            min_valid_per_condition=0,
        )


# ============================================================
# DONNÉES MANQUANTES ET APPARIEMENT
# ============================================================

def test_incomplete_participant_is_excluded():
    df = pd.DataFrame({
        "participant": [
            "p1", "p1",
            "p2", "p2",
            "p3",
        ],
        "plasticity": [
            C, P,
            C, P,
            C,
        ],
        "plasticity_index": [
            1.0, 0.4,
            1.2, 0.5,
            0.9,
        ],
    })

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="raw_mean_difference",
    )

    assert result["n"] == 2
    assert result["n_excluded_missing"] == 1
    assert result["excluded_participants"] == ["p3"]

    assert np.isclose(
        result["difference_moyenne_control_minus_perturbed"],
        0.65,
    )


def test_single_nan_measurement_excludes_pair_when_no_valid_trial():
    df = pd.DataFrame({
        "participant": [
            "p1", "p1",
            "p2", "p2",
            "p3", "p3",
        ],
        "plasticity": [C, P] * 3,
        "plasticity_index": [
            1.0, 0.4,
            1.2, np.nan,
            0.8, 0.2,
        ],
    })

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="raw_mean_difference",
    )

    assert result["n"] == 2
    assert result["excluded_participants"] == ["p2"]
    assert result["n_nan_measurements"] == 1


def test_all_incomplete_pairs_raise_error():
    df = pd.DataFrame({
        "participant": ["p1", "p2"],
        "plasticity": [C, P],
        "plasticity_index": [1.0, 0.4],
    })

    with pytest.raises(
        ValueError,
        match="Au moins deux participants complets",
    ):
        validate_manipulation(
            df,
            min_effect=0.5,
        )


def test_omit_trials_keeps_participant_with_enough_valid_trials():
    paired, report = prepare_paired_data(
        make_trials(),
        nan_policy="omit_trials",
        min_valid_per_condition=2,
    )

    assert list(paired.index) == ["p1", "p2", "p3"]
    assert report["n_nan_measurements"] == 1
    assert report["n_excluded_missing"] == 0

    assert np.isclose(
        paired.loc["p2", C],
        1.2,
    )


def test_omit_trials_excludes_when_below_min_valid():
    paired, report = prepare_paired_data(
        make_trials(),
        nan_policy="omit_trials",
        min_valid_per_condition=3,
    )

    assert "p2" not in paired.index
    assert report["excluded_participants"] == ["p2"]


def test_exclude_participant_removes_any_participant_with_nan():
    paired, report = prepare_paired_data(
        make_trials(),
        nan_policy="exclude_participant",
    )

    assert list(paired.index) == ["p1", "p3"]
    assert report["excluded_participants"] == ["p2"]
    assert report["n_excluded_for_nan_policy"] == 1


def test_policies_give_different_n_on_same_data():
    omitted = validate_manipulation(
        make_trials(),
        min_effect=0.5,
        effect_metric="raw_mean_difference",
        nan_policy="omit_trials",
        min_valid_per_condition=2,
    )

    excluded = validate_manipulation(
        make_trials(),
        min_effect=0.5,
        effect_metric="raw_mean_difference",
        nan_policy="exclude_participant",
        min_valid_per_condition=2,
    )

    assert omitted["n"] == 3
    assert excluded["n"] == 2


def test_missing_participant_ids_are_counted():
    df = make_trials()

    extra = pd.DataFrame({
        "participant": ["  ", None],
        "plasticity": [C, P],
        "plasticity_index": [5.0, 5.0],
    })

    paired, report = prepare_paired_data(
        pd.concat(
            [df, extra],
            ignore_index=True,
        ),
    )

    assert report["n_rows_missing_participant_id"] == 2
    assert list(paired.index) == ["p1", "p2", "p3"]


def test_numeric_participant_ids_are_supported():
    df = make_trials()

    df["participant"] = (
        df["participant"].str[1:].astype(int)
    )

    result = validate_manipulation(
        df,
        min_effect=0.5,
        min_valid_per_condition=2,
    )

    assert result["n"] == 3


def test_participants_with_nan_are_sorted_deterministically():
    df = pd.DataFrame({
        "participant": [10, 2, 10, 2],
        "plasticity": [C, C, P, P],
        "plasticity_index": [1.0, np.nan, 0.5, 0.4],
    })

    _, report = prepare_paired_data(df)

    assert report["participants_with_nan"] == [2]


# ============================================================
# VALIDATION DE LA DIRECTION ET DE L'EFFET
# ============================================================

def test_expected_direction_control_greater_than_perturbed():
    df = make_dataframe(
        [1.0, 1.2, 0.8],
        [0.4, 0.5, 0.2],
    )

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="cohen_dz",
        expected_direction="control_gt_perturbed",
    )

    assert result["effect_value"] > 0
    assert result["valide"] is True


def test_expected_direction_perturbed_greater_than_control():
    df = make_dataframe(
        [0.4, 0.5, 0.2],
        [1.0, 1.2, 0.8],
    )

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="cohen_dz",
        expected_direction="perturbed_gt_control",
    )

    assert result["effect_value"] < 0
    assert result["valide"] is True


def test_wrong_expected_direction_fails_validation():
    df = make_dataframe(
        [1.0, 1.2, 0.8],
        [0.4, 0.5, 0.2],
    )

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="cohen_dz",
        expected_direction="perturbed_gt_control",
    )

    assert result["valide"] is False


def test_two_sided_effect_uses_absolute_effect():
    df = make_dataframe(
        [1.0, 1.2, 0.8],
        [0.4, 0.5, 0.2],
    )

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="cohen_dz",
        expected_direction="two_sided",
    )

    assert abs(result["effect_value"]) >= 0.5
    assert result["valide"] is True


def test_small_effect_below_threshold_is_not_valid():
    df = make_dataframe(
        [1.0, 0.9, 1.1, 1.0],
        [0.9, 1.0, 1.0, 1.1],
    )

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="cohen_dz",
        expected_direction="control_gt_perturbed",
    )

    assert result["valide"] is False


# ============================================================
# DONNÉES INFINIES ET NON FINIES
# ============================================================

@pytest.mark.parametrize(
    "bad_value",
    [np.inf, -np.inf],
)
def test_infinite_measurement_is_rejected(bad_value):
    df = make_dataframe(
        [1.0, 1.2, bad_value],
        [0.4, 0.5, 0.2],
    )

    with pytest.raises(
        ValueError,
        match="infinies",
    ):
        validate_manipulation(
            df,
            min_effect=0.5,
        )


@pytest.mark.parametrize(
    "bad_value",
    [np.inf, -np.inf],
)
def test_infinite_delta_is_rejected(bad_value):
    df = pd.DataFrame({
        "participant": [
            "p1", "p2", "p3",
            "p1", "p2", "p3",
        ],
        "plasticity": [C, C, C, P, P, P],
        "delta": [
            1.0, 1.2, 0.8,
            0.4, bad_value, 0.2,
        ],
    })

    with pytest.raises(
        ValueError,
        match="infinies",
    ):
        compare_plasticity(df)


def test_bootstrap_rejects_non_finite_differences():
    with pytest.raises(
        ValueError,
        match="finies",
    ):
        _bootstrap_effect_ci(
            np.array([0.1, np.inf, 0.3]),
            effect_metric="raw_mean_difference",
        )


# ============================================================
# BOOTSTRAP ET REPRODUCTIBILITÉ
# ============================================================

def test_bootstrap_returns_valid_replication_count():
    differences = np.array([
        0.5, 0.7, 0.9, 1.0, 0.8,
    ])

    result = _bootstrap_effect_ci(
        differences,
        effect_metric="raw_mean_difference",
        n_bootstrap=1000,
        seed=42,
    )

    assert isinstance(result, dict)
    assert result["ci_available"] is True

    assert np.isfinite(result["ci_low"])
    assert np.isfinite(result["ci_high"])
    assert result["ci_low"] <= result["ci_high"]

    assert result["n_bootstrap_requested"] == 1000
    assert result["n_bootstrap_valid"] == 1000
    assert result["bootstrap_valid_rate"] == 1.0

    assert result["ci_unavailable_reason"] is None


def test_bootstrap_is_reproducible():
    differences = np.array([
        0.5, 0.7, 0.9, 1.0, 0.8,
    ])

    result_1 = _bootstrap_effect_ci(
        differences,
        effect_metric="raw_mean_difference",
        n_bootstrap=1000,
        seed=42,
    )

    result_2 = _bootstrap_effect_ci(
        differences,
        effect_metric="raw_mean_difference",
        n_bootstrap=1000,
        seed=42,
    )

    assert result_1 == result_2


def test_bootstrap_report_is_present():
    df = make_dataframe(
        [1.0, 1.2, 0.8],
        [0.4, 0.5, 0.2],
    )

    result = validate_manipulation(
        df,
        min_effect=0.5,
        effect_metric="raw_mean_difference",
        n_bootstrap=1000,
    )

    assert result["n_bootstrap_requested"] == 1000
    assert result["n_bootstrap_valid"] == 1000
    assert result["bootstrap_valid_rate"] == 1.0


# ============================================================
# DELTA POST ET COMPARAISON
# ============================================================

def test_plasticity_comparison_runs():
    rng = np.random.default_rng(1)
    rows = []

    for participant in range(1, 13):
        for plasticity in [C, P]:
            for contenu in ["A", "B"]:
                base = (
                    0.8
                    if plasticity == C
                    else 0.1
                )

                shift = (
                    base
                    if contenu == "A"
                    else 0.0
                )

                for _ in range(10):
                    rows.append({
                        "participant": participant,
                        "plasticity": plasticity,
                        "contenu": contenu,
                        "outcome": (
                            shift + rng.normal(0, 1)
                        ),
                    })

    result = compare_plasticity(
        delta_post(pd.DataFrame(rows))
    )

    assert result["n"] == 12
    assert (
        result["delta_control"]
        > result["delta_perturbed"]
    )
    assert "difference_moyenne" in result


def test_compare_plasticity_errors():
    missing_group = pd.DataFrame({
        "participant": ["p1", "p2"],
        "plasticity": [C, C],
        "delta": [1.0, 2.0],
    })

    with pytest.raises(
        ValueError,
        match="Groupe",
    ):
        compare_plasticity(missing_group)

    single_participant = pd.DataFrame({
        "participant": ["p1"],
        "plasticity": [C],
        "delta": [1.0],
    })

    with pytest.raises(ValueError):
        compare_plasticity(single_participant)

    incomplete = pd.DataFrame({
        "participant": ["p1", "p1"],
        "plasticity": [C, P],
        "delta": [1.0, 0.5],
    })

    with pytest.raises(
        ValueError,
        match="Au moins deux",
    ):
        compare_plasticity(incomplete)


def test_delta_post_missing_content():
    df = pd.DataFrame({
        "participant": ["p1"],
        "plasticity": [C],
        "contenu": ["A"],
        "outcome": [1.0],
    })

    with pytest.raises(
        ValueError,
        match="Contenu manquant",
    ):
        delta_post(df)


def test_delta_post_rejects_infinite_outcome():
    df = pd.DataFrame({
        "participant": ["p1", "p1"],
        "plasticity": [C, C],
        "contenu": ["A", "B"],
        "outcome": [np.inf, 0.5],
    })

    with pytest.raises(
        ValueError,
        match="infinies",
    ):
        delta_post(df)
