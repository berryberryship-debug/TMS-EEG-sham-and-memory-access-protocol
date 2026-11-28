
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
audit_edge_cases_v13_1.py

Audit déterministe des cas limites de plasticity_v13_1.py.

Objectifs :
1. Vérifier les seuils exacts pour la différence moyenne brute.
2. Vérifier les cas de variance nulle et presque nulle.
3. Vérifier les différences toutes nulles ou toutes identiques.
4. Vérifier le comportement avec de petits échantillons.
5. Vérifier les politiques de données manquantes.
6. Vérifier l'agrégation des observations par participant.
7. Vérifier la reproductibilité avec une graine identique.
8. Vérifier les paramètres invalides.
9. Vérifier la disponibilité des intervalles de confiance.
10. Vérifier la cohérence entre les métriques et les résultats.\n11. Vérifier l'inversion des conditions et le changement d'échelle positif.

Ce script ne modifie pas plasticity_v13_1.py.

Les exceptions attendues sont distinguées des échecs inattendus.

Sorties :
    audit_results_v13_1/edge_cases_results.csv
    audit_results_v13_1/edge_cases_report.txt

Exécution :
    python audit_edge_cases_v13_1.py

Répertoire personnalisé :
    python audit_edge_cases_v13_1.py --output-dir mon_repertoire

"""

from __future__ import annotations

import argparse
import math
import sys
import traceback

from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd

import plasticity_v13_1 as v13


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_VERSION = "13.1"

N_BOOTSTRAP = 1000
SEED = 20261128
CI_LEVEL = 0.95

DEFAULT_OUTPUT_DIR = "audit_results_v13_1"

RESULTS: List[Dict[str, Any]] = []


# ============================================================
# OUTILS DE RAPPORT
# ============================================================

def record(
    name: str,
    status: str,
    detail: str = "",
) -> None:
    RESULTS.append({
        "test": name,
        "status": status,
        "detail": str(detail),
    })


def run_test(
    name: str,
    function: Callable[[], Any],
) -> None:
    try:
        detail = function()
        record(name, "PASS", detail)

    except Exception as exc:
        record(
            name,
            "FAIL",
            f"{type(exc).__name__}: {exc}",
        )


def expect_exception(
    name: str,
    function: Callable[[], Any],
    expected_type: type = Exception,
    expected_message: str = None,
) -> None:
    try:
        function()

    except Exception as exc:
        if not isinstance(exc, expected_type):
            record(
                name,
                "FAIL",
                f"Type inattendu : {type(exc).__name__}: {exc}",
            )
            return

        if (
            expected_message is not None
            and str(exc) != expected_message
        ):
            record(
                name,
                "FAIL",
                f"Message inattendu : {exc}",
            )
            return

        record(
            name,
            "PASS",
            f"Exception vérifiée : {type(exc).__name__}: {exc}",
        )
        return

    record(
        name,
        "FAIL",
        "Aucune exception n'a été levée.",
    )


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def assert_close(
    actual: float,
    expected: float,
    tolerance: float = 1e-10,
    message: str = "",
) -> None:
    if not np.isclose(
        actual,
        expected,
        atol=tolerance,
        rtol=tolerance,
        equal_nan=False,
    ):
        raise AssertionError(
            message or f"{actual} != {expected}"
        )


# ============================================================
# DONNÉES ARTIFICIELLES
# ============================================================

def make_dataframe(
    differences: List[float],
) -> pd.DataFrame:
    """
    Construit un plan apparié.

    Pour chaque participant :
        control - perturbed = difference

    Chaque participant possède une observation par condition.
    """

    rows = []

    for i, difference in enumerate(differences):
        participant = f"P{i + 1:03d}"

        rows.append({
            "participant": participant,
            "plasticity": "plasticity_control",
            "plasticity_index": float(difference),
        })

        rows.append({
            "participant": participant,
            "plasticity": "plasticity_perturbed",
            "plasticity_index": 0.0,
        })

    return pd.DataFrame(rows)


def validate_raw(
    differences: List[float],
    min_effect: float = 0.3,
    seed: int = SEED,
    n_bootstrap: int = N_BOOTSTRAP,
    **kwargs: Any,
) -> Dict[str, Any]:

    df = make_dataframe(differences)

    parameters = {
        "plasticity_col": "plasticity_index",
        "group_col": "plasticity",
        "participant_col": "participant",
        "min_effect": min_effect,
        "effect_metric": "raw_mean_difference",
        "expected_direction": "control_gt_perturbed",
        "nan_policy": "omit_trials",
        "min_valid_per_condition": 1,
        "ci_level": CI_LEVEL,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }

    parameters.update(kwargs)

    return v13.validate_manipulation(df, **parameters)


def validate_dz(
    differences: List[float],
    min_effect: float = 0.5,
    seed: int = SEED,
    n_bootstrap: int = N_BOOTSTRAP,
) -> Dict[str, Any]:

    df = make_dataframe(differences)

    return v13.validate_manipulation(
        df,
        plasticity_col="plasticity_index",
        group_col="plasticity",
        participant_col="participant",
        min_effect=min_effect,
        effect_metric="cohen_dz",
        expected_direction="control_gt_perturbed",
        nan_policy="omit_trials",
        min_valid_per_condition=1,
        ci_level=CI_LEVEL,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


# ============================================================
# 1. SEUILS EXACTS
# ============================================================

def test_threshold_below() -> str:
    result = validate_raw(
        [0.299999] * 5,
        min_effect=0.3,
    )

    assert_true(result["ci_available"], "IC indisponible.")
    assert_close(result["ci_low"], 0.299999)
    assert_close(result["ci_high"], 0.299999)

    assert_true(
        result["valide"] is False,
        "Un effet inférieur au seuil a été accepté.",
    )

    return (
        f"Effet={result['effect_value']}; "
        f"seuil={result['effect_threshold']}; "
        f"valide={result['valide']}"
    )


def test_threshold_equal() -> str:
    result = validate_raw(
        [0.3] * 5,
        min_effect=0.3,
    )

    assert_true(result["ci_available"], "IC indisponible.")
    assert_close(result["ci_low"], 0.3)
    assert_close(result["ci_high"], 0.3)

    assert_true(
        result["valide"] is True,
        "L'égalité au seuil devrait satisfaire la règle >=.",
    )

    return (
        f"Effet={result['effect_value']}; "
        f"seuil={result['effect_threshold']}; "
        f"valide={result['valide']}"
    )


def test_threshold_above() -> str:
    result = validate_raw(
        [0.300001] * 5,
        min_effect=0.3,
    )

    assert_true(result["ci_available"], "IC indisponible.")
    assert_close(result["ci_low"], 0.300001)
    assert_close(result["ci_high"], 0.300001)

    assert_true(
        result["valide"] is True,
        "Un effet supérieur au seuil a été refusé.",
    )

    return (
        f"Effet={result['effect_value']}; "
        f"seuil={result['effect_threshold']}; "
        f"valide={result['valide']}"
    )


# ============================================================
# 2. DIFFÉRENCES TOUTES NULLes OU IDENTIQUES
# ============================================================

def test_all_zero_raw() -> str:
    result = validate_raw(
        [0.0] * 5,
        min_effect=0.3,
    )

    assert_true(result["ci_available"], "IC indisponible.")
    assert_close(result["effect_value"], 0.0)
    assert_close(result["ci_low"], 0.0)
    assert_close(result["ci_high"], 0.0)

    assert_true(
        result["valide"] is False,
        "Un effet nul ne doit pas satisfaire le seuil.",
    )

    return "Effet nul ; IC disponible ; validation négative."


def test_constant_nonzero_raw() -> str:
    result = validate_raw(
        [0.4] * 5,
        min_effect=0.3,
    )

    assert_true(result["ci_available"], "IC indisponible.")
    assert_close(result["effect_value"], 0.4)
    assert_close(result["ci_low"], 0.4)
    assert_close(result["ci_high"], 0.4)

    assert_true(
        result["valide"] is True,
        "L'effet constant supérieur au seuil devrait être valide.",
    )

    return "Effet constant ; IC ponctuel ; validation positive."


def test_constant_dz_undefined() -> None:
    """
    Pour des différences constantes non nulles,
    l'écart-type intra-sujet est nul.

    Cohen dz est donc indéfini.
    L'exception est vérifiée par expect_exception.
    """

    validate_dz([0.4] * 5)


# ============================================================
# 3. VARIANCE NULLE ET BOOTSTRAP INDÉFINI
# ============================================================

def test_private_bootstrap_constant() -> str:
    """
    Test direct de l'assistant interne de bootstrap.

    Ce test est volontairement distinct de validate_manipulation :
    il examine le comportement du bootstrap lorsque toutes les
    différences sont identiques et que dz est indéfini.
    """

    differences = np.array(
        [0.4, 0.4, 0.4, 0.4, 0.4],
        dtype=float,
    )

    result = v13._bootstrap_effect_ci(
        differences=differences,
        effect_metric="cohen_dz",
        ci_level=CI_LEVEL,
        n_bootstrap=N_BOOTSTRAP,
        seed=SEED,
    )

    assert_true(
        result["ci_available"] is False,
        "Un IC dz ne devrait pas être disponible.",
    )

    assert_true(
        result["n_bootstrap_valid"] == 0,
        "Toutes les réplications devraient être invalides.",
    )

    assert_true(
        result["bootstrap_valid_rate"] == 0.0,
        "Le taux de réplications valides devrait être nul.",
    )

    return (
        f"Demandées={result['n_bootstrap_requested']}; "
        f"valides={result['n_bootstrap_valid']}; "
        f"taux={result['bootstrap_valid_rate']}; "
        f"IC disponible={result['ci_available']}"
    )


# ============================================================
# 4. VARIANCE PRESQUE NULLE
# ============================================================

def test_near_zero_variance() -> str:
    differences = [
        0.300000000001,
        0.300000000002,
        0.299999999999,
        0.300000000003,
        0.299999999998,
    ]

    result = validate_dz(
        differences,
        min_effect=0.5,
    )

    assert_true(
        math.isfinite(result["effect_value"]),
        "L'estimation dz devrait être finie.",
    )

    assert_true(
        result["n"] == 5,
        "Le nombre de participants est incorrect.",
    )

    return (
        f"dz={result['effect_value']}; "
        f"IC disponible={result['ci_available']}; "
        f"réplications valides={result['n_bootstrap_valid']}"
    )


# ============================================================
# 5. PETIT ÉCHANTILLON ET RÉPLICATIONS INVALIDES
# ============================================================

def test_two_participants_dz() -> str:
    """
    Avec deux différences distinctes, les réplications bootstrap
    peuvent être constantes et donc produire un dz indéfini.

    La disponibilité de l'IC dépend du seuil minimal de réplications
    valides appliqué par V13.1.
    """

    result = validate_dz(
        [0.0, 1.0],
        min_effect=0.5,
        n_bootstrap=N_BOOTSTRAP,
    )

    assert_true(result["n"] == 2, "n devrait être égal à 2.")

    assert_true(
        result["n_bootstrap_valid"] < result["n_bootstrap_requested"],
        "Le scénario devrait produire des réplications invalides.",
    )

    assert_true(
        result["ci_available"] is False,
        "L'IC devrait être indisponible si le taux valide est insuffisant.",
    )

    return (
        f"n={result['n']}; "
        f"valides={result['n_bootstrap_valid']}/"
        f"{result['n_bootstrap_requested']}; "
        f"taux={result['bootstrap_valid_rate']}; "
        f"IC disponible={result['ci_available']}"
    )


def test_two_participants_raw() -> str:
    result = validate_raw(
        [0.2, 0.4],
        min_effect=0.1,
    )

    assert_true(result["n"] == 2, "n devrait être égal à 2.")
    assert_true(
        result["ci_available"],
        "L'IC de la différence moyenne devrait être disponible.",
    )

    return (
        f"n={result['n']}; "
        f"effet={result['effect_value']}; "
        f"IC=[{result['ci_low']}, {result['ci_high']}]"
    )


# ============================================================
# 6. REPRODUCTIBILITÉ
# ============================================================

def test_reproducibility() -> str:
    differences = [
        0.1,
        0.3,
        0.4,
        0.5,
        0.7,
        0.2,
        0.6,
        0.8,
    ]

    first = validate_raw(
        differences,
        min_effect=0.1,
        seed=12345,
    )

    second = validate_raw(
        differences,
        min_effect=0.1,
        seed=12345,
    )

    keys = [
        "effect_value",
        "ci_low",
        "ci_high",
        "n_bootstrap_requested",
        "n_bootstrap_valid",
        "bootstrap_valid_rate",
        "ci_available",
        "valide",
    ]

    for key in keys:
        a = first[key]
        b = second[key]

        if isinstance(a, (float, np.floating)):
            assert_true(
                np.isclose(a, b, equal_nan=True),
                f"Résultat non reproductible pour {key}.",
            )
        else:
            assert_true(
                a == b,
                f"Résultat non reproductible pour {key}.",
            )

    return "Même données et même graine : résultats identiques."


# ============================================================
# 7. SYMÉTRIE ET INVARIANCE D'ÉCHELLE
# ============================================================

def test_condition_inversion() -> str:
    """
    D -> -D :
    - l'effet estimé change de signe ;
    - l'IC [low, high] devient [-high, -low].

    Vérification pour la différence moyenne brute et Cohen dz.
    """

    differences = [
        0.1, 0.3, 0.4, 0.5,
        0.7, 0.2, 0.6, 0.8,
    ]

    for metric in ("raw_mean_difference", "cohen_dz"):
        if metric == "raw_mean_difference":
            original = validate_raw(
                differences,
                min_effect=0.01,
                seed=SEED,
            )
            inverted = validate_raw(
                [-x for x in differences],
                min_effect=0.01,
                seed=SEED,
            )
        else:
            original = validate_dz(
                differences,
                min_effect=0.01,
                seed=SEED,
            )
            inverted = validate_dz(
                [-x for x in differences],
                min_effect=0.01,
                seed=SEED,
            )

        assert_true(
            original["ci_available"] and inverted["ci_available"],
            f"IC indisponible pour {metric}.",
        )

        assert_close(
            inverted["effect_value"],
            -original["effect_value"],
            tolerance=1e-9,
            message=f"Inversion de l'effet incorrecte pour {metric}.",
        )

        assert_close(
            inverted["ci_low"],
            -original["ci_high"],
            tolerance=1e-9,
            message=f"Borne basse incorrecte après inversion pour {metric}.",
        )

        assert_close(
            inverted["ci_high"],
            -original["ci_low"],
            tolerance=1e-9,
            message=f"Borne haute incorrecte après inversion pour {metric}.",
        )

    return "Inversion vérifiée pour la différence brute et Cohen dz."


def test_positive_scale_transformation() -> str:
    """
    D -> aD, avec a > 0 :
    - l'effet brut et son IC sont multipliés par a ;
    - Cohen dz et son IC restent invariants.
    """

    differences = [
        0.1, 0.3, 0.4, 0.5,
        0.7, 0.2, 0.6, 0.8,
    ]
    factor = 3.7

    raw_original = validate_raw(
        differences,
        min_effect=0.1,
        seed=SEED,
    )
    raw_scaled = validate_raw(
        [factor * x for x in differences],
        min_effect=factor * 0.1,
        seed=SEED,
    )

    assert_true(
        raw_original["ci_available"] and raw_scaled["ci_available"],
        "IC brut indisponible.",
    )

    for key in ("effect_value", "ci_low", "ci_high"):
        assert_close(
            raw_scaled[key],
            factor * raw_original[key],
            tolerance=1e-9,
            message=f"Changement d'échelle incorrect pour {key}.",
        )

    dz_original = validate_dz(
        differences,
        min_effect=0.1,
        seed=SEED,
    )
    dz_scaled = validate_dz(
        [factor * x for x in differences],
        min_effect=0.1,
        seed=SEED,
    )

    assert_true(
        dz_original["ci_available"] and dz_scaled["ci_available"],
        "IC Cohen dz indisponible.",
    )

    for key in ("effect_value", "ci_low", "ci_high"):
        assert_close(
            dz_scaled[key],
            dz_original[key],
            tolerance=1e-9,
            message=f"Invariance de Cohen dz non respectée pour {key}.",
        )

    return (
        f"Facteur={factor}; effet brut et IC multipliés; "
        "Cohen dz et IC invariants."
    )


# ============================================================
# 8. DONNÉES MANQUANTES
# ============================================================

def make_missing_dataframe() -> pd.DataFrame:
    df = make_dataframe([
        0.2,
        0.3,
        0.4,
        0.5,
    ])

    # Deux essais pour P001 dans la condition control.
    extra_trial = pd.DataFrame([{
        "participant": "P001",
        "plasticity": "plasticity_control",
        "plasticity_index": 0.4,
    }])

    df = pd.concat(
        [df, extra_trial],
        ignore_index=True,
    )

    # Un seul essai devient manquant.
    mask = (
        (df["participant"] == "P001")
        & (df["plasticity"] == "plasticity_control")
    )

    first_index = df.index[mask][0]
    df.loc[first_index, "plasticity_index"] = np.nan

    return df



def test_nan_policy_omit_trials() -> str:
    df = make_missing_dataframe()

    paired, report = v13.prepare_paired_data(
        df,
        plasticity_col="plasticity_index",
        group_col="plasticity",
        participant_col="participant",
        nan_policy="omit_trials",
        min_valid_per_condition=1,
    )

    assert_true(
        "P001" in paired.index,
        "P001 devrait être conservé avec omit_trials.",
    )

    assert_true(
        report["n_nan_measurements"] == 1,
        "Le nombre de mesures manquantes est incorrect.",
    )

    return (
        f"Participants complets={report['n_complete_participants']}; "
        f"NaN={report['n_nan_measurements']}"
    )


def test_nan_policy_exclude_participant() -> str:
    df = make_missing_dataframe()

    paired, report = v13.prepare_paired_data(
        df,
        plasticity_col="plasticity_index",
        group_col="plasticity",
        participant_col="participant",
        nan_policy="exclude_participant",
        min_valid_per_condition=1,
    )

    assert_true(
        "P001" not in paired.index,
        "P001 devrait être exclu.",
    )

    assert_true(
        report["n_excluded_for_nan_policy"] == 1,
        "Le nombre de participants exclus est incorrect.",
    )

    return (
        f"Participants conservés={len(paired)}; "
        f"participants exclus={report['n_excluded_for_nan_policy']}"
    )


# ============================================================
# 8. AGRÉGATION DES OBSERVATIONS PAR PARTICIPANT
# ============================================================

def test_multiple_trials_aggregated() -> str:
    df = pd.DataFrame([
        {
            "participant": "P001",
            "plasticity": "plasticity_control",
            "plasticity_index": 0.2,
        },
        {
            "participant": "P001",
            "plasticity": "plasticity_control",
            "plasticity_index": 0.4,
        },
        {
            "participant": "P001",
            "plasticity": "plasticity_perturbed",
            "plasticity_index": 0.0,
        },
        {
            "participant": "P001",
            "plasticity": "plasticity_perturbed",
            "plasticity_index": 0.2,
        },
        {
            "participant": "P002",
            "plasticity": "plasticity_control",
            "plasticity_index": 0.5,
        },
        {
            "participant": "P002",
            "plasticity": "plasticity_perturbed",
            "plasticity_index": 0.1,
        },
    ])

    paired, _ = v13.prepare_paired_data(
        df,
        plasticity_col="plasticity_index",
        group_col="plasticity",
        participant_col="participant",
    )

    assert_true(
        len(paired) == 2,
        "Les observations doivent être agrégées par participant.",
    )

    assert_close(
        paired.loc["P001", "plasticity_control"],
        0.3,
    )

    assert_close(
        paired.loc["P001", "plasticity_perturbed"],
        0.1,
    )

    return "Les répétitions sont agrégées en moyennes par condition."


# ============================================================
# 9. COHÉRENCE DES MÉTRIQUES ET STATUTS
# ============================================================

def test_requested_metric_raw() -> str:
    result = validate_raw(
        [0.1, 0.2, 0.4, 0.5, 0.6],
        min_effect=0.1,
    )

    assert_true(
        result["effect_metric"] == "raw_mean_difference",
        "La métrique retournée est incorrecte.",
    )

    assert_close(
        result["effect_value"],
        result["difference_moyenne_control_minus_perturbed"],
    )

    return "La métrique retournée correspond à la différence moyenne."


def test_validation_matches_ci() -> str:
    result = validate_raw(
        [0.1, 0.2, 0.4, 0.5, 0.6],
        min_effect=0.1,
    )

    assert_true(
        result["ci_available"],
        "Ce test exige un IC disponible.",
    )

    expected = result["ci_low"] >= result["effect_threshold"]

    assert_true(
        bool(result["valide"]) == bool(expected),
        "Le statut valide ne correspond pas à la règle des bornes.",
    )

    return (
        f"ci_low={result['ci_low']}; "
        f"seuil={result['effect_threshold']}; "
        f"valide={result['valide']}"
    )


# ============================================================
# 10. PARAMÈTRES INVALIDES
# ============================================================

def test_invalid_n_bootstrap() -> None:
    validate_raw(
        [0.1, 0.2, 0.3],
        n_bootstrap=999,
    )


def test_invalid_min_effect() -> None:
    validate_raw(
        [0.1, 0.2, 0.3],
        min_effect=0.0,
    )


def test_invalid_ci_level() -> None:
    validate_raw(
        [0.1, 0.2, 0.3],
        ci_level=1.0,
    )


def test_invalid_seed() -> None:
    validate_raw(
        [0.1, 0.2, 0.3],
        seed=-1,
    )


def test_invalid_metric() -> None:
    df = make_dataframe([0.1, 0.2, 0.3])

    v13.validate_manipulation(
        df,
        min_effect=0.1,
        effect_metric="metric_inconnue",
    )


def test_invalid_direction() -> None:
    df = make_dataframe([0.1, 0.2, 0.3])

    v13.validate_manipulation(
        df,
        min_effect=0.1,
        expected_direction="direction_inconnue",
    )


def test_invalid_nan_policy() -> None:
    df = make_dataframe([0.1, 0.2, 0.3])

    v13.prepare_paired_data(
        df,
        nan_policy="politique_inconnue",
    )


def test_invalid_min_valid_per_condition() -> None:
    df = make_dataframe([0.1, 0.2, 0.3])

    v13.prepare_paired_data(
        df,
        min_valid_per_condition=0,
    )


# ============================================================
# 11. DONNÉES STRUCTURELLEMENT INVALIDES
# ============================================================

def test_missing_expected_group() -> None:
    df = make_dataframe([0.1, 0.2, 0.3])

    df = df[
        df["plasticity"] == "plasticity_control"
    ].copy()

    v13.prepare_paired_data(df)


def test_unknown_group() -> None:
    df = make_dataframe([0.1, 0.2, 0.3])

    df.loc[
        df["plasticity"] == "plasticity_control",
        "plasticity",
    ] = "unknown_group"

    v13.prepare_paired_data(df)


def test_insufficient_participants() -> None:
    validate_raw(
        [0.3],
        min_effect=0.1,
    )


# ============================================================
# 12. EXÉCUTION
# ============================================================

def check_version() -> None:
    actual = getattr(v13, "__version__", None)

    if actual != EXPECTED_VERSION:
        raise RuntimeError(
            f"Version attendue : {EXPECTED_VERSION}; "
            f"version importée : {actual}"
        )


def execute_audit() -> None:

    # Seuils
    run_test("threshold_below", test_threshold_below)
    run_test("threshold_equal", test_threshold_equal)
    run_test("threshold_above", test_threshold_above)

    # Variance et estimands
    run_test("all_zero_raw", test_all_zero_raw)
    run_test("constant_nonzero_raw", test_constant_nonzero_raw)

    expect_exception(
        "constant_dz_estimand_undefined",
        test_constant_dz_undefined,
        expected_type=ValueError,
        expected_message="L'effet choisi ne peut pas être calculé.",
    )

    run_test(
        "private_bootstrap_constant_dz",
        test_private_bootstrap_constant,
    )

    run_test(
        "near_zero_variance_dz",
        test_near_zero_variance,
    )

    # Petits échantillons
    run_test(
        "two_participants_dz",
        test_two_participants_dz,
    )

    run_test(
        "two_participants_raw",
        test_two_participants_raw,
    )

    # Reproductibilité
    run_test(
        "same_seed_reproducibility",
        test_reproducibility,
    )

    # Symétrie et invariance d'échelle
    run_test(
        "condition_inversion",
        test_condition_inversion,
    )

    run_test(
        "positive_scale_transformation",
        test_positive_scale_transformation,
    )

    # Valeurs manquantes
    run_test(
        "nan_policy_omit_trials",
        test_nan_policy_omit_trials,
    )

    run_test(
        "nan_policy_exclude_participant",
        test_nan_policy_exclude_participant,
    )

    # Agrégation
    run_test(
        "multiple_trials_aggregated",
        test_multiple_trials_aggregated,
    )

    # Cohérence
    run_test(
        "requested_metric_raw",
        test_requested_metric_raw,
    )

    run_test(
        "validation_matches_ci",
        test_validation_matches_ci,
    )

    # Paramètres invalides
    expect_exception(
        "invalid_n_bootstrap",
        test_invalid_n_bootstrap,
    )

    expect_exception(
        "invalid_min_effect",
        test_invalid_min_effect,
    )

    expect_exception(
        "invalid_ci_level",
        test_invalid_ci_level,
    )

    expect_exception(
        "invalid_seed",
        test_invalid_seed,
    )

    expect_exception(
        "invalid_metric",
        test_invalid_metric,
    )

    expect_exception(
        "invalid_direction",
        test_invalid_direction,
    )

    expect_exception(
        "invalid_nan_policy",
        test_invalid_nan_policy,
    )

    expect_exception(
        "invalid_min_valid_per_condition",
        test_invalid_min_valid_per_condition,
    )

    # Données structurellement invalides
    expect_exception(
        "missing_expected_group",
        test_missing_expected_group,
    )

    expect_exception(
        "unknown_group",
        test_unknown_group,
    )

    expect_exception(
        "insufficient_participants",
        test_insufficient_participants,
    )


# ============================================================
# 13. EXPORT DES RÉSULTATS
# ============================================================

def export_results(output_dir: Path) -> None:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(RESULTS)

    csv_path = output_dir / "edge_cases_results.csv"
    txt_path = output_dir / "edge_cases_report.txt"

    results_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8",
    )

    total = len(results_df)

    passed = int(
        (results_df["status"] == "PASS").sum()
    )

    failed = int(
        (results_df["status"] == "FAIL").sum()
    )

    lines = [
        "AUDIT DES CAS LIMITES — V13.1",
        "=" * 60,
        "",
        f"Version attendue : {EXPECTED_VERSION}",
        f"Version importée : {getattr(v13, '__version__', 'inconnue')}",
        "",
        f"Nombre de tests : {total}",
        f"PASS : {passed}",
        f"FAIL : {failed}",
        "",
        "DÉTAIL DES TESTS",
        "-" * 60,
    ]

    for row in RESULTS:
        lines.append(
            f"[{row['status']}] {row['test']}"
        )

        if row["detail"]:
            lines.append(
                f"    {row['detail']}"
            )

    lines.extend([
        "",
        "INTERPRÉTATION",
        "-" * 60,
    ])

    if failed == 0:
        lines.append(
            "Aucun échec inattendu dans les tests exécutés."
        )
    else:
        lines.append(
            "Des échecs ont été détectés. "
            "Ils doivent être examinés avant toute clôture."
        )

    lines.extend([
        "",
        "LIMITES DE CET AUDIT",
        "-" * 60,
        "Cet audit ne démontre pas la couverture statistique globale.",
        "Il ne remplace pas l'audit de stabilité du bootstrap.",
        "L'inversion des conditions et le changement d'échelle positif",
        "sont testés pour les deux métriques.",
        "Le test de traçabilité des identifiants rééchantillonnés",
        "sera traité dans audit_bootstrap_v13_1.py.",
        "Le cas d'une seule réplication valide n'est pas forcé ici :",
        "l'interface actuelle ne permet pas d'injecter directement",
        "une séquence arbitraire de réplications bootstrap.",
        "",
        "Fichiers de sortie :",
        str(csv_path),
        str(txt_path),
    ])

    txt_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print()
    print("=" * 60)
    print("RÉSULTAT DE L'AUDIT")
    print("=" * 60)
    print(f"Tests : {total}")
    print(f"PASS  : {passed}")
    print(f"FAIL  : {failed}")
    print()
    print(f"CSV : {csv_path}")
    print(f"TXT : {txt_path}")

    if failed:
        print()
        print("ATTENTION : audit avec échecs.")
        sys.exit(1)


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Audit des cas limites de V13.1."
    )

    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Répertoire de sortie des rapports.",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("AUDIT EDGE CASES — V13.1")
    print("=" * 60)

    try:
        check_version()

    except Exception as exc:
        print(f"ERREUR DE VERSION : {exc}")
        sys.exit(2)

    print(f"Version : {v13.__version__}")
    print(f"Bootstrap par test : {N_BOOTSTRAP}")
    print(f"Graine de référence : {SEED}")
    print()

    execute_audit()

    export_results(
        Path(args.output_dir)
    )


if __name__ == "__main__":
    main()

