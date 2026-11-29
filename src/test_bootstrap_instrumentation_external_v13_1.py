
cd ~/plasticity_v13_1

cat > test_bootstrap_instrumentation_external_v13_1.py <<'PY'
# test_bootstrap_instrumentation_external_v13_1.py
#
# Instrumentation externe du bootstrap V13.1.
#
# Objectif :
# Vérifier le mécanisme réel de rééchantillonnage utilisé par
# plasticity_v13_1._bootstrap_effect_ci.
#
# Ce fichier ne modifie pas plasticity_v13_1.py.
#
# Exécution :
# python -m pytest -v test_bootstrap_instrumentation_external_v13_1.py

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import plasticity_v13_1 as v13


EXPECTED_VERSION = "13.1"
N_BOOTSTRAP = 1000
SEED = 20261128

DIFFERENCES = np.array([1.0, 2.0, 3.0, 4.0])

# Référence conservée avant toute instrumentation.
ORIGINAL_DEFAULT_RNG = np.random.default_rng


class LoggedGenerator:
    """Proxy du générateur NumPy enregistrant chaque appel à choice."""

    def __init__(self, generator, calls):
        self.generator = generator
        self.calls = calls

    def choice(self, *args, **kwargs):
        population = args[0] if args else kwargs["a"]

        size = kwargs.get(
            "size",
            args[1] if len(args) > 1 else None,
        )

        replace = kwargs.get(
            "replace",
            args[2] if len(args) > 2 else True,
        )

        sample = self.generator.choice(*args, **kwargs)

        self.calls.append({
            "population": np.asarray(population).copy(),
            "sample": np.asarray(sample).copy(),
            "size": size,
            "replace": replace,
        })

        return sample


def run_instrumented(
    differences,
    effect_metric="raw_mean_difference",
    seed=SEED,
    monkeypatch=None,
):
    """Exécute le bootstrap en enregistrant ses appels à choice."""

    calls = []

    def instrumented_default_rng(seed_value=None):
        generator = ORIGINAL_DEFAULT_RNG(seed_value)
        return LoggedGenerator(generator, calls)

    if monkeypatch is None:
        raise RuntimeError("La fixture monkeypatch est nécessaire.")

    monkeypatch.setattr(
        v13.np.random,
        "default_rng",
        instrumented_default_rng,
    )

    result = v13._bootstrap_effect_ci(
        np.asarray(differences, dtype=float),
        effect_metric=effect_metric,
        ci_level=0.95,
        n_bootstrap=N_BOOTSTRAP,
        seed=seed,
    )

    return result, calls


def make_paired_dataframe():
    """Construit quatre participants avec deux essais par condition."""

    rows = []

    control_means = [10.0, 20.0, 30.0, 40.0]
    perturbed_means = [9.0, 18.0, 27.0, 36.0]

    for index, (control, perturbed) in enumerate(
        zip(control_means, perturbed_means),
        start=1,
    ):
        participant = f"P{index}"

        for value in (control - 0.5, control + 0.5):
            rows.append({
                "participant": participant,
                "plasticity": "plasticity_control",
                "plasticity_index": value,
            })

        for value in (perturbed - 0.5, perturbed + 0.5):
            rows.append({
                "participant": participant,
                "plasticity": "plasticity_perturbed",
                "plasticity_index": value,
            })

    return pd.DataFrame(rows)


def test_choice_est_appele_sur_les_differences(monkeypatch):
    """Un appel choice doit être effectué par réplication."""

    _, calls = run_instrumented(
        DIFFERENCES,
        monkeypatch=monkeypatch,
    )

    assert len(calls) == N_BOOTSTRAP

    for call in calls:
        np.testing.assert_array_equal(
            call["population"],
            DIFFERENCES,
        )


def test_tirages_avec_remise_taille_et_comptage(monkeypatch):
    """Chaque réplication tire n valeurs avec remise."""

    _, calls = run_instrumented(
        DIFFERENCES,
        monkeypatch=monkeypatch,
    )

    assert len(calls) == N_BOOTSTRAP

    for call in calls:
        assert call["size"] == len(DIFFERENCES)
        assert call["replace"] is True
        assert len(call["sample"]) == len(DIFFERENCES)

        assert np.all(
            np.isin(call["sample"], DIFFERENCES)
        )


def test_construction_amont_des_differences_intra_sujet(
    monkeypatch,
):
    """Vérifie l'appariement avant le bootstrap."""

    df = make_paired_dataframe()

    paired, report = v13.prepare_paired_data(df)

    assert report["n_complete_participants"] == 4
    assert len(paired) == 4

    assert list(paired.columns) == list(v13.GROUPS)

    differences = (
        paired["plasticity_control"]
        - paired["plasticity_perturbed"]
    ).to_numpy(dtype=float)

    expected = np.array([1.0, 2.0, 3.0, 4.0])

    np.testing.assert_allclose(differences, expected)

    _, calls = run_instrumented(
        differences,
        monkeypatch=monkeypatch,
    )

    assert len(calls) == N_BOOTSTRAP

    for call in calls:
        np.testing.assert_array_equal(
            call["population"],
            expected,
        )


def test_moyennes_possibles_pour_deux_observations(
    monkeypatch,
):
    """Les moyennes bootstrap de [1, 10] sont 1, 5.5 ou 10."""

    differences = np.array([1.0, 10.0])

    _, calls = run_instrumented(
        differences,
        monkeypatch=monkeypatch,
    )

    possible_means = {1.0, 5.5, 10.0}

    observed_means = {
        float(np.mean(call["sample"]))
        for call in calls
    }

    assert observed_means
    assert observed_means.issubset(possible_means)

    assert len(calls) == N_BOOTSTRAP


def test_reproductibilite_meme_graine(monkeypatch):
    """Une même graine reproduit les mêmes tirages."""

    _, calls_a = run_instrumented(
        DIFFERENCES,
        seed=SEED,
        monkeypatch=monkeypatch,
    )

    _, calls_b = run_instrumented(
        DIFFERENCES,
        seed=SEED,
        monkeypatch=monkeypatch,
    )

    assert len(calls_a) == N_BOOTSTRAP
    assert len(calls_b) == N_BOOTSTRAP

    for a, b in zip(calls_a, calls_b):
        np.testing.assert_array_equal(
            a["sample"],
            b["sample"],
        )


def test_graines_differentes(monkeypatch):
    """Deux graines distinctes peuvent produire des tirages distincts."""

    _, calls_a = run_instrumented(
        DIFFERENCES,
        seed=SEED,
        monkeypatch=monkeypatch,
    )

    _, calls_b = run_instrumented(
        DIFFERENCES,
        seed=SEED + 1,
        monkeypatch=monkeypatch,
    )

    assert len(calls_a) == N_BOOTSTRAP
    assert len(calls_b) == N_BOOTSTRAP

    identical = all(
        np.array_equal(a["sample"], b["sample"])
        for a, b in zip(calls_a, calls_b)
    )

    assert not identical


def test_cohen_dz_variance_nulle(monkeypatch):
    """Une variance nulle rend l'IC de Cohen dz indisponible."""

    constant = np.array([2.0, 2.0, 2.0, 2.0])

    result, calls = run_instrumented(
        constant,
        effect_metric="cohen_dz",
        monkeypatch=monkeypatch,
    )

    assert len(calls) == N_BOOTSTRAP

    assert result["ci_available"] is False
    assert result["n_bootstrap_requested"] == N_BOOTSTRAP
    assert result["n_bootstrap_valid"] == 0
    assert result["bootstrap_valid_rate"] == 0.0

    assert np.isnan(result["ci_low"])
    assert np.isnan(result["ci_high"])

    assert result["ci_unavailable_reason"]


def test_meme_flux_aleatoire_entre_metriques(monkeypatch):
    """Les deux métriques consomment les mêmes tirages pour une graine donnée."""

    _, raw_calls = run_instrumented(
        DIFFERENCES,
        effect_metric="raw_mean_difference",
        seed=SEED,
        monkeypatch=monkeypatch,
    )

    _, dz_calls = run_instrumented(
        DIFFERENCES,
        effect_metric="cohen_dz",
        seed=SEED,
        monkeypatch=monkeypatch,
    )

    assert len(raw_calls) == N_BOOTSTRAP
    assert len(dz_calls) == N_BOOTSTRAP

    for raw, dz in zip(raw_calls, dz_calls):
        np.testing.assert_array_equal(
            raw["sample"],
            dz["sample"],
        )


def test_version_v13_1():
    """Vérifie la version réellement importée."""

    assert getattr(v13, "__version__", None) == EXPECTED_VERSION
PY

python -m py_compile test_bootstrap_instrumentation_external_v13_1.py
