
# test_bootstrap_instrumentation_v13_1.py
#
# Instrumentation externe du bootstrap V13.1.
# Aucun changement de plasticity_v13_1.py.
#
# Statut : spécification des tests, résultats à établir par exécution.
#
# Périmètre :
# - Construction des paires par participant
# - Calcul des différences intra-sujet
# - Fidélité du rééchantillonnage par valeurs
# - Tirage avec remise
# - Nombre exact de réplications
# - Reproductibilité
# - Cas singulier de Cohen dz
# - Contrat logiciel du flux aléatoire entre métriques
#
# Hors périmètre :
# - Reconstruction des indices internes de participants
# - Couverture et calibration Monte Carlo
# - Validité biologique de la manipulation

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import plasticity_v13_1 as v13


# ============================================================
# 1. STRUCTURE DES APPELS INTERCEPTÉS
# ============================================================

@dataclass
class ChoiceCall:
    population: np.ndarray
    sampled: np.ndarray
    size: Any
    replace: bool


class LoggedGenerator:
    """Proxy transparent enregistrant les appels à choice()."""

    def __init__(self, generator, calls):
        self._generator = generator
        self._calls = calls

    def choice(self, population, *args, **kwargs):
        sampled = self._generator.choice(
            population,
            *args,
            **kwargs,
        )

        size = kwargs.get(
            "size",
            args[0] if len(args) >= 1 else None,
        )

        replace = kwargs.get(
            "replace",
            args[1] if len(args) >= 2 else True,
        )

        self._calls.append(
            ChoiceCall(
                population=np.asarray(population).copy(),
                sampled=np.asarray(sampled).copy(),
                size=size,
                replace=bool(replace),
            )
        )

        return sampled

    def __getattr__(self, name):
        return getattr(self._generator, name)


# ============================================================
# 2. INSTRUMENTATION DU GÉNÉRATEUR ALÉATOIRE
# ============================================================

def call_bootstrap(
    differences,
    seed=12345,
    n_bootstrap=1000,
    metric="raw_mean_difference",
):
    calls = []

    original_default_rng = np.random.default_rng

    def logged_default_rng(seed=None):
        generator = original_default_rng(seed)
        return LoggedGenerator(generator, calls)

    with patch.object(
        v13.np.random,
        "default_rng",
        side_effect=logged_default_rng,
    ):
        result = v13._bootstrap_effect_ci(
            differences=np.asarray(differences, dtype=float),
            effect_metric=metric,
            ci_level=0.95,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    return result, calls


# ============================================================
# 3. FONCTIONS UTILITAIRES
# ============================================================

REQUIRED_RESULT_KEYS = {
    "ci_available",
    "ci_low",
    "ci_high",
    "ci_unavailable_reason",
    "n_bootstrap_requested",
    "n_bootstrap_valid",
    "bootstrap_valid_rate",
    "minimum_required",
}


def validate_result_schema(result):
    """Refuse les retours incomplets ou de structure inattendue."""

    assert isinstance(result, dict), (
        "Le résultat bootstrap doit être un dictionnaire."
    )

    missing = REQUIRED_RESULT_KEYS - set(result.keys())

    assert not missing, (
        f"Clés absentes du résultat bootstrap : {sorted(missing)}"
    )


def get_ci(result):
    """Extraction stricte des bornes de l'intervalle."""

    validate_result_schema(result)

    return (
        result["ci_low"],
        result["ci_high"],
    )


def get_samples(calls, n):
    """Récupère les échantillons réellement générés."""

    rows = []

    for call in calls:
        sampled = np.asarray(call.sampled)

        # V13.1 effectue un tirage individuel par réplication.
        assert sampled.ndim == 1
        assert sampled.size == n

        rows.append(sampled)

    return rows


def count_samples(calls, n):
    """Compte les réplications effectivement interceptées."""

    total = 0

    for call in calls:
        sampled = np.asarray(call.sampled)

        assert sampled.ndim == 1
        assert sampled.size == n

        total += 1

    return total


def assert_available_ci(result):
    """Vérifie qu'un intervalle annoncé disponible est exploitable."""

    validate_result_schema(result)

    assert result["ci_available"] is True

    low, high = get_ci(result)

    assert np.isfinite(low)
    assert np.isfinite(high)
    assert low <= high
    assert result["ci_unavailable_reason"] is None


# ============================================================
# 4. TESTS STRUCTURELS DU BOOTSTRAP PAR VALEURS
# ============================================================

def test_choice_est_appele_sur_les_differences():
    differences = np.array(
        [101.25, 202.50, 303.75, 404.125]
    )

    result, calls = call_bootstrap(differences)

    validate_result_schema(result)

    assert len(calls) == 1000

    for call in calls:
        np.testing.assert_array_equal(
            call.population,
            differences,
        )


def test_tirages_avec_remise_taille_et_comptage():
    differences = np.array(
        [101.25, 202.50, 303.75, 404.125]
    )

    n = len(differences)
    n_boot = 1000

    _, calls = call_bootstrap(
        differences,
        n_bootstrap=n_boot,
    )

    assert len(calls) == n_boot

    for call in calls:
        assert call.replace is True
        assert call.size == n

    assert count_samples(calls, n) == n_boot

    samples = get_samples(calls, n)
    allowed = set(differences.tolist())

    for sample in samples:
        assert len(sample) == n
        assert set(sample.tolist()).issubset(allowed)


# ============================================================
# 5. CONSTRUCTION DES PAIRES PAR PARTICIPANT
# ============================================================

def test_construction_amont_des_differences_intra_sujet():
    """
    Vérifie la chaîne complète :

    DataFrame
        -> prepare_paired_data()
        -> moyennes par participant et condition
        -> différences intra-sujet
        -> population du bootstrap.
    """

    control_group, perturbed_group = tuple(v13.GROUPS)

    assert control_group == "plasticity_control"
    assert perturbed_group == "plasticity_perturbed"

    expected_by_participant = {
        "P1": 1.0,
        "P2": 2.0,
        "P3": 3.0,
        "P4": 4.0,
    }

    control_means = {
        "P1": 11.0,
        "P2": 22.0,
        "P3": 33.0,
        "P4": 44.0,
    }

    perturbed_means = {
        "P1": 10.0,
        "P2": 20.0,
        "P3": 30.0,
        "P4": 40.0,
    }

    rows = []

    # Ordre volontairement mélangé :
    # l'appariement doit dépendre des identifiants,
    # pas de la position des lignes dans le DataFrame.

    participant_order = ["P3", "P1", "P4", "P2"]

    for participant in participant_order:
        control = control_means[participant]
        perturbed = perturbed_means[participant]

        rows.extend([
            {
                "participant": participant,
                "plasticity": control_group,
                "plasticity_index": control - 1.0,
            },
            {
                "participant": participant,
                "plasticity": perturbed_group,
                "plasticity_index": perturbed - 1.0,
            },
            {
                "participant": participant,
                "plasticity": control_group,
                "plasticity_index": control + 1.0,
            },
            {
                "participant": participant,
                "plasticity": perturbed_group,
                "plasticity_index": perturbed + 1.0,
            },
        ])

    df = pd.DataFrame(rows)

    paired, report = v13.prepare_paired_data(
        df,
        nan_policy="omit_trials",
        min_valid_per_condition=1,
    )

    # Vérification du rapport de préparation.
    assert report["n_participants_total"] == 4
    assert report["n_complete_participants"] == 4
    assert report["n_excluded_missing"] == 0
    assert report["n_nan_measurements"] == 0

    # Vérification des moyennes et de l'alignement individuel.
    assert set(paired.index) == set(expected_by_participant)

    for participant, expected_difference in (
        expected_by_participant.items()
    ):
        observed_difference = (
            paired.loc[participant, control_group]
            - paired.loc[participant, perturbed_group]
        )

        assert observed_difference == pytest.approx(
            expected_difference
        )

    # Différences transmises au bootstrap dans l'ordre
    # réel des participants du DataFrame paired.
    differences = (
        paired[control_group] - paired[perturbed_group]
    ).to_numpy(dtype=float)

    expected_population = np.array(
        [
            expected_by_participant[participant]
            for participant in paired.index
        ],
        dtype=float,
    )

    np.testing.assert_array_equal(
        differences,
        expected_population,
    )

    result, calls = call_bootstrap(
        differences,
        n_bootstrap=1000,
    )

    validate_result_schema(result)

    assert len(calls) == 1000

    for call in calls:
        np.testing.assert_array_equal(
            call.population,
            expected_population,
        )


# ============================================================
# 6. SUPPORT DISCRET DES MOYENNES BOOTSTRAP
# ============================================================

def test_moyennes_possibles_pour_deux_observations():
    differences = np.array([1.0, 10.0])

    _, calls = call_bootstrap(
        differences,
        n_bootstrap=1000,
    )

    samples = get_samples(calls, 2)

    possible_means = {
        1.0,
        5.5,
        10.0,
    }

    assert len(samples) == 1000

    for sample in samples:
        assert float(np.mean(sample)) in possible_means


# ============================================================
# 7. REPRODUCTIBILITÉ
# ============================================================

def test_reproductibilite_meme_graine():
    differences = np.array(
        [1.25, 2.50, 3.75, 4.125]
    )

    result_1, calls_1 = call_bootstrap(
        differences,
        seed=12345,
    )

    result_2, calls_2 = call_bootstrap(
        differences,
        seed=12345,
    )

    samples_1 = get_samples(calls_1, len(differences))
    samples_2 = get_samples(calls_2, len(differences))

    assert len(samples_1) == 1000
    assert len(samples_2) == 1000

    for a, b in zip(samples_1, samples_2):
        np.testing.assert_array_equal(a, b)

    assert_available_ci(result_1)
    assert_available_ci(result_2)

    np.testing.assert_allclose(
        get_ci(result_1),
        get_ci(result_2),
        rtol=0,
        atol=0,
    )


def test_graines_differentes():
    differences = np.array(
        [1.25, 2.50, 3.75, 4.125, 5.50]
    )

    _, calls_1 = call_bootstrap(
        differences,
        seed=100,
    )

    _, calls_2 = call_bootstrap(
        differences,
        seed=200,
    )

    samples_1 = get_samples(calls_1, len(differences))
    samples_2 = get_samples(calls_2, len(differences))

    assert len(samples_1) == 1000
    assert len(samples_2) == 1000

    same_sequence = all(
        np.array_equal(a, b)
        for a, b in zip(samples_1, samples_2)
    )

    assert not same_sequence


# ============================================================
# 8. CAS SINGULIER DE COHEN DZ
# ============================================================

def test_cohen_dz_variance_nulle():
    differences = np.array(
        [4.0, 4.0, 4.0, 4.0]
    )

    result, calls = call_bootstrap(
        differences,
        metric="cohen_dz",
    )

    validate_result_schema(result)

    assert len(calls) == 1000

    for call in calls:
        np.testing.assert_array_equal(
            call.population,
            differences,
        )

        assert call.replace is True
        assert call.size == len(differences)

    assert result["ci_available"] is False
    assert result["n_bootstrap_requested"] == 1000
    assert result["n_bootstrap_valid"] == 0
    assert result["bootstrap_valid_rate"] == 0.0

    assert np.isnan(result["ci_low"])
    assert np.isnan(result["ci_high"])

    assert isinstance(
        result["ci_unavailable_reason"],
        str,
    )

    assert result["ci_unavailable_reason"]


# ============================================================
# 9. CONTRAT LOGICIEL SPÉCIFIQUE V13.1
# ============================================================

def test_meme_flux_aleatoire_entre_metriques():
    """
    Contrat logiciel propre à V13.1.

    À graine identique, les deux métriques doivent consommer
    le même flux de tirages, car le rééchantillonnage précède
    le calcul de la métrique dans chaque itération.

    Cette propriété n'est pas une exigence universelle
    de la théorie du bootstrap.
    """

    differences = np.array(
        [1.25, 2.50, 3.75, 4.125]
    )

    _, raw_calls = call_bootstrap(
        differences,
        seed=54321,
        metric="raw_mean_difference",
    )

    _, dz_calls = call_bootstrap(
        differences,
        seed=54321,
        metric="cohen_dz",
    )

    raw_samples = get_samples(
        raw_calls,
        len(differences),
    )

    dz_samples = get_samples(
        dz_calls,
        len(differences),
    )

    assert len(raw_samples) == 1000
    assert len(dz_samples) == 1000

    for raw, dz in zip(raw_samples, dz_samples):
        np.testing.assert_array_equal(raw, dz)


# ============================================================
# 10. IDENTIFICATION DE LA VERSION
# ============================================================

def test_version_v13_1():
    assert v13.__version__ == "13.1"
