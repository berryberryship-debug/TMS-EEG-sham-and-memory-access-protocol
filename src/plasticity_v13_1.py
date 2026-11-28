
# audit_monte_carlo.py
#
# Audit Monte Carlo de plasticity_v13_1.py
#
# Dépendances : numpy, pandas
#
# Fichiers :
#   audit_monte_carlo.py
#   plasticity_v13_1.py
#
# Seuils :
#   raw_mean_difference = 0.3
#   cohen_dz = 0.5
#
# Direction :
#   control_gt_perturbed
#
# Les IC et les statuts de validation sont obtenus par
# validate_manipulation de V13.1.
#
# Sorties :
#   *_details.csv
#   *_summary.csv
#   *_stability_details.csv
#   *_stability_dataset_summary.csv
#   *_stability_summary.csv

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

import plasticity_v13_1 as v13


EXPECTED_VERSION = "13.1"

METRICS = (
    "raw_mean_difference",
    "cohen_dz",
)

FAMILIES = (
    "normal",
    "skewed",
    "heavy_tail",
    "outlier",
    "low_variance",
    "constant",
)

PARTICIPANT_SIZES = (2, 3, 5, 10, 20, 50)
TRUE_DZ_VALUES = (0.0, 0.2, 0.5, 0.8)
MISSING_RATES = (0.0, 0.10)

MIN_EFFECTS = {
    "raw_mean_difference": 0.3,
    "cohen_dz": 0.5,
}

MIN_VALID_BOOTSTRAP = 100
MIN_BOOTSTRAP_VALID_RATE = 0.80


# ============================================================
# VALIDATION DU MODULE
# ============================================================

def verify_imported_module(expected_path=None):
    version = getattr(v13, "__version__", None)

    if version != EXPECTED_VERSION:
        raise RuntimeError(
            f"Version importée : {version!r}. "
            f"Version attendue : {EXPECTED_VERSION!r}."
        )

    imported_file = getattr(v13, "__file__", None)

    if imported_file is None:
        raise RuntimeError(
            "Impossible de déterminer le chemin du module."
        )

    imported_path = Path(imported_file).resolve()

    if imported_path.name != "plasticity_v13_1.py":
        raise RuntimeError(
            f"Module inattendu : {imported_path}"
        )

    if expected_path is None:
        expected = (
            Path(__file__).resolve().with_name(
                "plasticity_v13_1.py"
            )
        )
    else:
        expected = Path(expected_path).resolve()

    if imported_path != expected:
        raise RuntimeError(
            "Le fichier importé ne correspond pas au fichier attendu.\n"
            f"Importé : {imported_path}\n"
            f"Attendu : {expected}"
        )

    if not imported_path.exists():
        raise RuntimeError(
            f"Fichier V13.1 introuvable : {imported_path}"
        )

    if not callable(
        getattr(v13, "validate_manipulation", None)
    ):
        raise RuntimeError(
            "validate_manipulation est absente ou non appelable."
        )

    if not callable(
        getattr(v13, "_bootstrap_effect_ci", None)
    ):
        raise RuntimeError(
            "_bootstrap_effect_ci est absente ou non appelable."
        )

    return str(imported_path)


# ============================================================
# VALIDATION DES ARGUMENTS
# ============================================================

def validate_arguments(args):
    if args.n_simulations < 1:
        raise ValueError(
            "--n-simulations doit être >= 1."
        )

    if args.n_bootstrap < 1000:
        raise ValueError(
            "--n-bootstrap doit être >= 1000."
        )

    if args.stability_datasets < 1:
        raise ValueError(
            "--stability-datasets doit être >= 1."
        )

    if args.stability_seeds < 1:
        raise ValueError(
            "--stability-seeds doit être >= 1."
        )

    if not 0 < args.ci_level < 1:
        raise ValueError(
            "--ci-level doit être compris entre 0 et 1."
        )

    if args.expected_direction not in (
        "control_gt_perturbed",
        "perturbed_gt_control",
        "two_sided",
    ):
        raise ValueError(
            "Direction de validation inconnue."
        )

    for name, value in (
        (
            "min_effect_raw_mean_difference",
            args.min_effect_raw_mean_difference,
        ),
        (
            "min_effect_cohen_dz",
            args.min_effect_cohen_dz,
        ),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                f"{name} doit être fini et strictement positif."
            )


def get_min_effect(metric):
    return MIN_EFFECTS[metric]


# ============================================================
# OUTILS NUMÉRIQUES
# ============================================================

def safe_float(value, default=np.nan):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default

    return result if np.isfinite(result) else default


def safe_int(value, default=np.nan):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def safe_mean(values):
    series = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    return float(series.mean()) if len(series) else np.nan


def safe_median(values):
    series = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    return float(series.median()) if len(series) else np.nan


def safe_sd(values):
    series = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    return (
        float(series.std(ddof=1))
        if len(series) > 1
        else np.nan
    )


def safe_iqr(values):
    series = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    if len(series) == 0:
        return np.nan

    return float(
        series.quantile(0.75)
        - series.quantile(0.25)
    )


# ============================================================
# GÉNÉRATION DES DIFFÉRENCES APPARIÉES
# ============================================================

def generate_differences(
    n_participants,
    true_dz,
    family,
    seed,
):
    """
    Génère D_i = Y_control - Y_perturbed.

    Les distributions non dégénérées ont une variance
    théorique égale à true_sd**2.

    Pour constant :
        variance vraie = 0 ;
        Cohen dz est indéfini.
    """

    if n_participants < 2:
        raise ValueError(
            "n_participants doit être >= 2."
        )

    rng = np.random.default_rng(seed)

    if family == "constant":
        true_raw_effect = float(true_dz)

        return {
            "differences": np.full(
                n_participants,
                true_raw_effect,
                dtype=float,
            ),
            "true_raw_effect": true_raw_effect,
            "true_dz": np.nan,
            "true_sd": 0.0,
        }

    true_sd = (
        1e-6 if family == "low_variance" else 1.0
    )

    true_raw_effect = true_dz * true_sd

    if family == "normal":
        noise = rng.normal(
            0.0,
            true_sd,
            n_participants,
        )

    elif family == "skewed":
        noise = (
            rng.exponential(
                scale=true_sd,
                size=n_participants,
            )
            - true_sd
        )

    elif family == "heavy_tail":
        df = 3

        noise = (
            rng.standard_t(
                df,
                size=n_participants,
            )
            * true_sd
            / np.sqrt(df / (df - 2))
        )

    elif family == "outlier":
        probability = 0.02
        amplitude = 5.0 * true_sd

        base_variance = (
            true_sd**2
            - probability * amplitude**2
        )

        if base_variance <= 0:
            raise ValueError(
                "Paramètres de la famille outlier incompatibles."
            )

        base = rng.normal(
            0.0,
            np.sqrt(base_variance),
            n_participants,
        )

        is_outlier = (
            rng.random(n_participants) < probability
        )

        signs = rng.choice(
            (-1.0, 1.0),
            size=n_participants,
        )

        noise = (
            base
            + is_outlier * signs * amplitude
        )

    else:
        raise ValueError(
            f"Famille inconnue : {family}"
        )

    return {
        "differences": true_raw_effect + noise,
        "true_raw_effect": float(true_raw_effect),
        "true_dz": float(true_dz),
        "true_sd": float(true_sd),
    }


# ============================================================
# DONNÉES MANQUANTES MCAR
# ============================================================

def apply_missingness(
    differences,
    missing_rate,
    seed,
):
    if not 0 <= missing_rate < 1:
        raise ValueError(
            "missing_rate doit être compris entre 0 et 1."
        )

    if missing_rate == 0:
        return differences.copy(), 0

    rng = np.random.default_rng(seed)

    keep = (
        rng.random(len(differences)) >= missing_rate
    )

    return (
        differences[keep],
        int((~keep).sum()),
    )


# ============================================================
# PARAMÈTRES VRAIS
# ============================================================

def true_effect_for_metric(scenario, metric):
    if metric == "raw_mean_difference":
        return (
            float(scenario["true_raw_effect"]),
            True,
        )

    if metric == "cohen_dz":
        if not np.isfinite(scenario["true_dz"]):
            return np.nan, False

        return (
            float(scenario["true_dz"]),
            True,
        )

    raise ValueError(
        f"Métrique inconnue : {metric}"
    )


# ============================================================
# ESTIMATION PONCTUELLE
# ============================================================

def point_estimate(differences, metric):
    differences = np.asarray(
        differences,
        dtype=float,
    )

    if len(differences) == 0:
        return np.nan

    mean_difference = float(
        np.mean(differences)
    )

    if metric == "raw_mean_difference":
        return mean_difference

    if metric == "cohen_dz":
        if len(differences) < 2:
            return np.nan

        sd = float(
            np.std(differences, ddof=1)
        )

        if not np.isfinite(sd) or sd == 0:
            return np.nan

        return mean_difference / sd

    raise ValueError(
        f"Métrique inconnue : {metric}"
    )


# ============================================================
# CONSTRUCTION DU DATAFRAME APPARIÉ POUR V13.1
# ============================================================

def make_validation_dataframe(differences):
    """
    Construit deux observations par participant.

    Y_control = D_i
    Y_perturbed = 0

    Ainsi :
        Y_control - Y_perturbed = D_i

    Les groupes utilisent les libellés attendus par V13.1.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    n = len(differences)

    return pd.DataFrame(
        {
            "participant": (
                list(range(n))
                + list(range(n))
            ),
            "plasticity": (
                ["plasticity_control"] * n
                + ["plasticity_perturbed"] * n
            ),
            "plasticity_index": (
                differences.tolist()
                + [0.0] * n
            ),
        }
    )


# ============================================================
# EXTRACTION DES RÉSULTATS V13.1
# ============================================================

def extract_v13_result(
    result,
    n_bootstrap,
):
    """
    Normalise le dictionnaire de validate_manipulation.

    Les valeurs de compte bootstrap sont conservées lorsqu'elles
    sont présentes dans le rapport V13.1. Elles ne sont pas
    inventées lorsqu'elles ne sont pas exposées.
    """

    if not isinstance(result, dict):
        raise TypeError(
            "validate_manipulation doit retourner un dictionnaire."
        )

    ci_low = safe_float(
        result.get(
            "ci_low",
            result.get("effect_ci_low", np.nan),
        )
    )

    ci_high = safe_float(
        result.get(
            "ci_high",
            result.get("effect_ci_high", np.nan),
        )
    )

    ci_available_value = result.get(
        "ci_available",
        None,
    )

    if ci_available_value is None:
        ci_available = (
            np.isfinite(ci_low)
            and np.isfinite(ci_high)
        )
    else:
        ci_available = bool(ci_available_value)

    if (
        not np.isfinite(ci_low)
        or not np.isfinite(ci_high)
        or ci_low > ci_high
    ):
        ci_available = False

    n_valid = safe_int(
        result.get(
            "n_bootstrap_valid",
            result.get("n_valid_bootstrap", np.nan),
        )
    )

    valid_rate = safe_float(
        result.get(
            "bootstrap_valid_rate",
            result.get("valid_bootstrap_fraction", np.nan),
        )
    )

    if np.isfinite(n_valid) and not np.isfinite(valid_rate):
        valid_rate = n_valid / n_bootstrap

    if np.isfinite(valid_rate) and not np.isfinite(n_valid):
        n_valid = int(round(valid_rate * n_bootstrap))

    if (
        np.isfinite(n_valid)
        and (
            n_valid < 0
            or n_valid > n_bootstrap
        )
    ):
        raise ValueError(
            "Le nombre de réplications bootstrap est incohérent."
        )

    if (
        np.isfinite(valid_rate)
        and not 0 <= valid_rate <= 1
    ):
        raise ValueError(
            "Le taux de réplications bootstrap est incohérent."
        )

    if ci_available:
        width = ci_high - ci_low
        reason = None
    else:
        width = np.nan
        reason = result.get(
            "ci_unavailable_reason",
            result.get(
                "ci_reason",
                "IC indisponible selon le rapport V13.1.",
            ),
        )

    if "valide" not in result:
        raise KeyError(
            "Le rapport V13.1 ne contient pas le champ 'valide'."
        )

    return {
        "ci_low": ci_low if ci_available else np.nan,
        "ci_high": ci_high if ci_available else np.nan,
        "ci_width": width,
        "ci_available": bool(ci_available),
        "ci_unavailable_reason": reason,
        "bootstrap_error": False,
        "n_bootstrap_requested": int(n_bootstrap),
        "n_bootstrap_valid": n_valid,
        "bootstrap_valid_rate": valid_rate,
        "valid": bool(result["valide"]),
        "v13_report": result,
    }


# ============================================================
# APPEL DE VALIDATE_MANIPULATION V13.1
# ============================================================

def call_v13_validation(
    differences,
    metric,
    ci_level,
    n_bootstrap,
    seed,
    min_effect,
    expected_direction,
):
    """
    Appelle la validation réelle V13.1.

    Cette fonction délègue à V13.1 :
      - le calcul de l'effet ;
      - le bootstrap ;
      - la disponibilité de l'IC ;
      - le critère de validation.
    """

    if len(differences) < 2:
        return {
            "ci_low": np.nan,
            "ci_high": np.nan,
            "ci_width": np.nan,
            "ci_available": False,
            "ci_unavailable_reason": (
                "Moins de deux participants observés."
            ),
            "bootstrap_error": False,
            "n_bootstrap_requested": int(n_bootstrap),
            "n_bootstrap_valid": 0,
            "bootstrap_valid_rate": 0.0,
            "valid": False,
        }

    df = make_validation_dataframe(
        differences
    )

    try:
        result = v13.validate_manipulation(
            df=df,
            plasticity_col="plasticity_index",
            group_col="plasticity",
            participant_col="participant",
            min_effect=min_effect,
            effect_metric=metric,
            expected_direction=expected_direction,
            nan_policy="omit_trials",
            min_valid_per_condition=1,
            ci_level=ci_level,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

        return extract_v13_result(
            result,
            n_bootstrap=n_bootstrap,
        )

    except Exception as exc:
        return {
            "ci_low": np.nan,
            "ci_high": np.nan,
            "ci_width": np.nan,
            "ci_available": False,
            "ci_unavailable_reason": (
                f"{type(exc).__name__}: {exc}"
            ),
            "bootstrap_error": True,
            "n_bootstrap_requested": int(n_bootstrap),
            "n_bootstrap_valid": np.nan,
            "bootstrap_valid_rate": np.nan,
            "valid": False,
        }


# ============================================================
# UNE SIMULATION MONTE CARLO
# ============================================================

def run_one_simulation(
    n_participants,
    target_dz,
    family,
    missing_rate,
    ci_level,
    n_bootstrap,
    simulation_seed,
    min_effects,
    expected_direction,
):
    scenario = generate_differences(
        n_participants=n_participants,
        true_dz=target_dz,
        family=family,
        seed=simulation_seed,
    )

    observed, n_missing = apply_missingness(
        scenario["differences"],
        missing_rate=missing_rate,
        seed=simulation_seed + 1,
    )

    rows = []

    for metric_index, metric in enumerate(METRICS):
        true_effect, estimand_defined = (
            true_effect_for_metric(
                scenario,
                metric,
            )
        )

        min_effect = min_effects[metric]

        bootstrap_seed = (
            simulation_seed
            + 100
            + metric_index
        )

        if not estimand_defined:
            result = {
                "ci_low": np.nan,
                "ci_high": np.nan,
                "ci_width": np.nan,
                "ci_available": False,
                "ci_unavailable_reason": (
                    "Estimand indéfini : variance vraie nulle."
                ),
                "bootstrap_error": False,
                "n_bootstrap_requested": int(n_bootstrap),
                "n_bootstrap_valid": np.nan,
                "bootstrap_valid_rate": np.nan,
                "valid": False,
            }

        else:
            result = call_v13_validation(
                differences=observed,
                metric=metric,
                ci_level=ci_level,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
                min_effect=min_effect,
                expected_direction=expected_direction,
            )

        estimate = point_estimate(
            observed,
            metric,
        )

        if not estimand_defined:
            covered = np.nan
            valid = np.nan

        else:
            # Un IC indisponible est non couvert.
            covered = bool(
                result["ci_available"]
                and result["ci_low"] <= true_effect
                <= result["ci_high"]
            )

            valid = bool(result["valid"])

        rows.append(
            {
                "n_participants_target": int(n_participants),
                "n_participants_observed": int(len(observed)),
                "n_missing": int(n_missing),
                "missing_rate": float(missing_rate),
                "family": family,
                "target_dz": float(target_dz),
                "true_raw_effect": float(
                    scenario["true_raw_effect"]
                ),
                "true_sd": float(scenario["true_sd"]),
                "true_dz": (
                    float(scenario["true_dz"])
                    if np.isfinite(scenario["true_dz"])
                    else np.nan
                ),
                "effect_metric": metric,
                "min_effect": float(min_effect),
                "expected_direction": expected_direction,
                "true_effect": (
                    float(true_effect)
                    if estimand_defined
                    else np.nan
                ),
                "estimand_defined": bool(estimand_defined),
                "point_estimate": estimate,
                "ci_low": result["ci_low"],
                "ci_high": result["ci_high"],
                "ci_width": result["ci_width"],
                "ci_available": bool(
                    result["ci_available"]
                ),
                "ci_unavailable_reason": (
                    result["ci_unavailable_reason"]
                ),
                "bootstrap_error": bool(
                    result["bootstrap_error"]
                ),
                "n_bootstrap_requested": int(
                    result["n_bootstrap_requested"]
                ),
                "n_bootstrap_valid": (
                    result["n_bootstrap_valid"]
                ),
                "bootstrap_valid_rate": (
                    result["bootstrap_valid_rate"]
                ),
                "covered": covered,
                "valid": valid,
                "simulation_seed": int(simulation_seed),
                "bootstrap_seed": int(bootstrap_seed),
            }
        )

    return rows


# ============================================================
# SYNTHÈSE DES SIMULATIONS MONTE CARLO
# ============================================================

def summarize_details(details):
    grouping = [
        "family",
        "n_participants_target",
        "target_dz",
        "missing_rate",
        "effect_metric",
    ]

    rows = []

    for keys, group in details.groupby(
        grouping,
        dropna=False,
    ):
        (
            family,
            n_participants,
            target_dz,
            missing_rate,
            metric,
        ) = keys

        n_total = len(group)

        defined = group.loc[
            group["estimand_defined"].astype(bool)
        ]

        n_defined = len(defined)
        n_undefined = n_total - n_defined

        available = defined.loc[
            defined["ci_available"].astype(bool)
        ]

        n_available = len(available)
        n_unavailable = n_defined - n_available

        errors_mask = defined[
            "bootstrap_error"
        ].astype(bool)

        n_errors = int(errors_mask.sum())

        n_unavailable_non_error = (
            n_unavailable - n_errors
        )

        # IC indisponibles comptés comme non couverts.
        n_covered = int(
            defined["covered"].fillna(False).astype(bool).sum()
        )

        coverage_global = (
            n_covered / n_defined
            if n_defined > 0
            else np.nan
        )

        coverage_conditional = (
            int(
                available["covered"].fillna(False)
                .astype(bool).sum()
            ) / n_available
            if n_available > 0
            else np.nan
        )

        estimates = defined[
            "point_estimate"
        ].dropna()

        if len(estimates):
            true_values = defined.loc[
                estimates.index,
                "true_effect",
            ]

            estimation_errors = (
                estimates - true_values
            ).to_numpy(dtype=float)

            bias = float(
                np.mean(estimation_errors)
            )

            rmse = float(
                np.sqrt(
                    np.mean(estimation_errors**2)
                )
            )
        else:
            bias = np.nan
            rmse = np.nan

        widths = available["ci_width"].dropna()

        mean_width = safe_mean(widths)
        sd_width = safe_sd(widths)

        cv_width = (
            sd_width / mean_width
            if (
                np.isfinite(sd_width)
                and np.isfinite(mean_width)
                and mean_width != 0
            )
            else np.nan
        )

        rows.append(
            {
                "family": family,
                "n_participants": int(n_participants),
                "target_dz": target_dz,
                "missing_rate": missing_rate,
                "effect_metric": metric,
                "min_effect": get_min_effect(metric),
                "n_simulations_total": n_total,
                "n_estimands_defined": n_defined,
                "n_estimands_undefined": n_undefined,
                "estimand_undefined_rate": (
                    n_undefined / n_total
                    if n_total else np.nan
                ),
                "n_ci_available": n_available,
                "n_ci_unavailable": n_unavailable,
                "n_ci_unavailable_non_error": (
                    n_unavailable_non_error
                ),
                "n_bootstrap_errors": n_errors,
                "ci_unavailable_rate_among_defined": (
                    n_unavailable / n_defined
                    if n_defined else np.nan
                ),
                "bootstrap_error_rate_among_defined": (
                    n_errors / n_defined
                    if n_defined else np.nan
                ),
                "coverage_global_defined": coverage_global,
                "coverage_when_ci_available": coverage_conditional,
                "bias": bias,
                "rmse": rmse,
                "mean_ci_width": mean_width,
                "median_ci_width": safe_median(widths),
                "iqr_ci_width": safe_iqr(widths),
                "sd_ci_width": sd_width,
                "cv_ci_width": cv_width,
                "mean_ci_low": safe_mean(
                    available["ci_low"]
                ),
                "mean_ci_high": safe_mean(
                    available["ci_high"]
                ),
                "mean_bootstrap_valid_rate": safe_mean(
                    defined["bootstrap_valid_rate"]
                ),
                "valid_rate": safe_mean(
                    defined["valid"].astype(float)
                ),
            }
        )

    return pd.DataFrame(rows).sort_values(
        [
            "family",
            "n_participants",
            "target_dz",
            "effect_metric",
        ]
    )


# ============================================================
# AUDIT DE STABILITÉ
# ============================================================

def run_stability_audit(
    n_datasets,
    n_seeds,
    n_participants,
    target_dz,
    family,
    missing_rate,
    ci_level,
    n_bootstrap,
    min_effects,
    expected_direction,
    seed,
):
    """
    Réanalyse chaque jeu fixe avec plusieurs graines bootstrap.

    Les données ne changent pas entre les graines d'un même jeu.
    """

    rows = []

    for dataset_index in range(n_datasets):
        dataset_seed = (
            seed + dataset_index * 100000
        )

        scenario = generate_differences(
            n_participants=n_participants,
            true_dz=target_dz,
            family=family,
            seed=dataset_seed,
        )

        observed, n_missing = apply_missingness(
            scenario["differences"],
            missing_rate=missing_rate,
            seed=dataset_seed + 1,
        )

        for metric_index, metric in enumerate(METRICS):
            true_effect, estimand_defined = (
                true_effect_for_metric(
                    scenario,
                    metric,
                )
            )

            min_effect = min_effects[metric]

            for seed_index in range(n_seeds):
                bootstrap_seed = (
                    dataset_seed
                    + 1000
                    + metric_index * 100000
                    + seed_index
                )

                if not estimand_defined:
                    result = {
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "ci_width": np.nan,
                        "ci_available": False,
                        "ci_unavailable_reason": (
                            "Estimand indéfini : variance vraie nulle."
                        ),
                        "bootstrap_error": False,
                        "n_bootstrap_valid": np.nan,
                        "bootstrap_valid_rate": np.nan,
                        "valid": np.nan,
                    }
                else:
                    result = call_v13_validation(
                        differences=observed,
                        metric=metric,
                        ci_level=ci_level,
                        n_bootstrap=n_bootstrap,
                        seed=bootstrap_seed,
                        min_effect=min_effect,
                        expected_direction=expected_direction,
                    )

                rows.append(
                    {
                        "family": family,
                        "n_participants": int(n_participants),
                        "target_dz": float(target_dz),
                        "true_dz": (
                            float(scenario["true_dz"])
                            if np.isfinite(scenario["true_dz"])
                            else np.nan
                        ),
                        "true_raw_effect": float(
                            scenario["true_raw_effect"]
                        ),
                        "missing_rate": float(missing_rate),
                        "dataset_index": int(dataset_index),
                        "dataset_seed": int(dataset_seed),
                        "seed_index": int(seed_index),
                        "effect_metric": metric,
                        "min_effect": float(min_effect),
                        "estimand_defined": bool(
                            estimand_defined
                        ),
                        "n_participants_observed": int(
                            len(observed)
                        ),
                        "n_missing": int(n_missing),
                        "ci_low": result["ci_low"],
                        "ci_high": result["ci_high"],
                        "ci_width": result["ci_width"],
                        "ci_available": bool(
                            result["ci_available"]
                        ),
                        "ci_unavailable_reason": (
                            result["ci_unavailable_reason"]
                        ),
                        "bootstrap_error": bool(
                            result["bootstrap_error"]
                        ),
                        "n_bootstrap_valid": (
                            result.get(
                                "n_bootstrap_valid",
                                np.nan,
                            )
                        ),
                        "bootstrap_valid_rate": (
                            result.get(
                                "bootstrap_valid_rate",
                                np.nan,
                            )
                        ),
                        "valid": result["valid"],
                        "bootstrap_seed": int(bootstrap_seed),
                    }
                )

    return pd.DataFrame(rows)


# ============================================================
# NIVEAU 1 : RÉSUMÉ PAR JEU DE DONNÉES
# ============================================================

def summarize_stability_per_dataset(stability):
    grouping = [
        "family",
        "n_participants",
        "target_dz",
        "true_dz",
        "true_raw_effect",
        "missing_rate",
        "dataset_index",
        "dataset_seed",
        "effect_metric",
        "estimand_defined",
    ]

    rows = []

    for keys, group in stability.groupby(
        grouping,
        dropna=False,
    ):
        (
            family,
            n_participants,
            target_dz,
            true_dz,
            true_raw_effect,
            missing_rate,
            dataset_index,
            dataset_seed,
            metric,
            estimand_defined,
        ) = keys

        n_seeds = len(group)

        if not bool(estimand_defined):
            rows.append(
                {
                    "family": family,
                    "n_participants": n_participants,
                    "target_dz": target_dz,
                    "true_dz": true_dz,
                    "true_raw_effect": true_raw_effect,
                    "missing_rate": missing_rate,
                    "dataset_index": dataset_index,
                    "dataset_seed": dataset_seed,
                    "effect_metric": metric,
                    "estimand_defined": False,
                    "n_seeds_requested": n_seeds,
                    "n_ci_available": 0,
                    "n_bootstrap_errors": 0,
                    "ci_available_rate": np.nan,
                    "bootstrap_error_rate": np.nan,
                    "ci_low_sd": np.nan,
                    "ci_high_sd": np.nan,
                    "mean_ci_width": np.nan,
                    "median_ci_width": np.nan,
                    "iqr_ci_width": np.nan,
                    "sd_ci_width": np.nan,
                    "cv_ci_width": np.nan,
                    "valid_rate": np.nan,
                    "valid_status_agreement": np.nan,
                }
            )
            continue

        available = group.loc[
            group["ci_available"].astype(bool)
            & ~group["bootstrap_error"].astype(bool)
        ]

        n_available = len(available)

        n_errors = int(
            group["bootstrap_error"].astype(bool).sum()
        )

        ci_lows = available["ci_low"].dropna()
        ci_highs = available["ci_high"].dropna()
        widths = available["ci_width"].dropna()

        valid_values = group["valid"].dropna().astype(bool)

        if len(valid_values):
            valid_rate = float(valid_values.mean())

            agreement = max(
                valid_rate,
                1.0 - valid_rate,
            )
        else:
            valid_rate = np.nan
            agreement = np.nan

        mean_width = safe_mean(widths)
        sd_width = safe_sd(widths)

        cv_width = (
            sd_width / mean_width
            if (
                np.isfinite(sd_width)
                and np.isfinite(mean_width)
                and mean_width != 0
            )
            else np.nan
        )

        rows.append(
            {
                "family": family,
                "n_participants": int(n_participants),
                "target_dz": target_dz,
                "true_dz": true_dz,
                "true_raw_effect": true_raw_effect,
                "missing_rate": missing_rate,
                "dataset_index": int(dataset_index),
                "dataset_seed": int(dataset_seed),
                "effect_metric": metric,
                "estimand_defined": True,
                "n_seeds_requested": int(n_seeds),
                "n_ci_available": int(n_available),
                "n_bootstrap_errors": int(n_errors),
                "ci_available_rate": (
                    n_available / n_seeds
                    if n_seeds else np.nan
                ),
                "bootstrap_error_rate": (
                    n_errors / n_seeds
                    if n_seeds else np.nan
                ),
                "ci_low_sd": safe_sd(ci_lows),
                "ci_high_sd": safe_sd(ci_highs),
                "mean_ci_width": mean_width,
                "median_ci_width": safe_median(widths),
                "iqr_ci_width": safe_iqr(widths),
                "sd_ci_width": sd_width,
                "cv_ci_width": cv_width,
                "valid_rate": valid_rate,
                "valid_status_agreement": agreement,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# NIVEAU 2 : SYNTHÈSE ENTRE LES JEUX DE DONNÉES
# ============================================================

def summarize_stability_between_datasets(dataset_summary):
    grouping = [
        "family",
        "n_participants",
        "target_dz",
        "true_dz",
        "true_raw_effect",
        "missing_rate",
        "effect_metric",
    ]

    rows = []

    for keys, group in dataset_summary.groupby(
        grouping,
        dropna=False,
    ):
        (
            family,
            n_participants,
            target_dz,
            true_dz,
            true_raw_effect,
            missing_rate,
            metric,
        ) = keys

        defined = group.loc[
            group["estimand_defined"].astype(bool)
        ]

        rows.append(
            {
                "family": family,
                "n_participants": int(n_participants),
                "target_dz": target_dz,
                "true_dz": true_dz,
                "true_raw_effect": true_raw_effect,
                "missing_rate": missing_rate,
                "effect_metric": metric,
                "n_datasets_total": len(group),
                "n_datasets_defined": len(defined),
                "estimand_undefined_rate": (
                    1.0 - len(defined) / len(group)
                    if len(group) else np.nan
                ),
                "mean_ci_available_rate": safe_mean(
                    defined["ci
