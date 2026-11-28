
# audit_monte_carlo.py
#
# Audit Monte Carlo de plasticity_v13_1.py
#
# Fichier autonome à placer dans le même répertoire que :
# plasticity_v13_1.py
#
# Paramètres convenus :
#   min_effect_raw_mean_difference = 0.3
#   min_effect_cohen_dz = 0.5
#   expected_direction = control_gt_perturbed
#
# Sorties :
#   *_details.csv
#   *_summary.csv
#   *_stability_details.csv
#   *_stability_dataset_summary.csv
#   *_stability_summary.csv

from __future__ import annotations

import argparse
import inspect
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

MIN_VALID_BOOTSTRAP = 100
MIN_BOOTSTRAP_VALID_RATE = 0.80

EXPECTED_DIRECTION = "control_gt_perturbed"

MIN_EFFECTS = {
    "raw_mean_difference": 0.3,
    "cohen_dz": 0.5,
}


# ============================================================
# VALIDATION
# ============================================================

def validate_arguments(args):
    if args.n_simulations < 1:
        raise ValueError("--n-simulations doit être >= 1.")

    if args.n_bootstrap < 100:
        raise ValueError("--n-bootstrap doit être >= 100.")

    if args.stability_datasets < 1:
        raise ValueError("--stability-datasets doit être >= 1.")

    if args.stability_seeds < 1:
        raise ValueError("--stability-seeds doit être >= 1.")

    if not 0 < args.ci_level < 1:
        raise ValueError("--ci-level doit être entre 0 et 1.")

    if args.min_effect_raw_mean_difference <= 0:
        raise ValueError("Le seuil brut doit être positif.")

    if args.min_effect_cohen_dz <= 0:
        raise ValueError("Le seuil Cohen dz doit être positif.")


def verify_imported_module(expected_path=None):
    version = getattr(v13, "__version__", None)

    if version != EXPECTED_VERSION:
        raise RuntimeError(
            f"Version importée : {version!r}; "
            f"version attendue : {EXPECTED_VERSION!r}."
        )

    imported_file = getattr(v13, "__file__", None)

    if imported_file is None:
        raise RuntimeError(
            "Impossible de déterminer le chemin du module."
        )

    imported_path = Path(imported_file).resolve()

    if imported_path.name != "plasticity_v13_1.py":
        raise RuntimeError(
            f"Mauvais module importé : {imported_path}"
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
            "Le fichier V13.1 importé ne correspond pas "
            "au fichier attendu.\n"
            f"Importé : {imported_path}\n"
            f"Attendu : {expected}"
        )

    if not hasattr(v13, "_bootstrap_effect_ci"):
        raise RuntimeError(
            "_bootstrap_effect_ci est absent de V13.1."
        )

    if not hasattr(v13, "validate_manipulation"):
        raise RuntimeError(
            "validate_manipulation est absent de V13.1."
        )

    return str(imported_path)


# ============================================================
# OUTILS NUMÉRIQUES
# ============================================================

def safe_mean(values):
    x = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    return float(x.mean()) if len(x) else np.nan


def safe_median(values):
    x = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    return float(x.median()) if len(x) else np.nan


def safe_sd(values):
    x = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    return float(x.std(ddof=1)) if len(x) > 1 else np.nan


def safe_iqr(values):
    x = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    if len(x) == 0:
        return np.nan

    return float(
        x.quantile(0.75) - x.quantile(0.25)
    )


def minimum_valid_bootstrap(n_bootstrap):
    return max(
        MIN_VALID_BOOTSTRAP,
        math.ceil(
            MIN_BOOTSTRAP_VALID_RATE * n_bootstrap
        ),
    )


# ============================================================
# RÉSULTAT BOOTSTRAP INDISPONIBLE
# ============================================================

def unavailable_result(
    n_bootstrap,
    reason,
    error=False,
    n_valid=np.nan,
    valid_rate=np.nan,
):
    return {
        "ci_low": np.nan,
        "ci_high": np.nan,
        "ci_width": np.nan,
        "ci_available": False,
        "ci_unavailable_reason": reason,
        "bootstrap_error": bool(error),
        "n_bootstrap_requested": int(n_bootstrap),
        "n_bootstrap_valid": n_valid,
        "bootstrap_valid_rate": valid_rate,
    }


# ============================================================
# APPEL DU BOOTSTRAP V13.1
# ============================================================

def call_v13_bootstrap(
    differences,
    effect_metric,
    ci_level,
    n_bootstrap,
    seed,
):
    try:
        result = v13._bootstrap_effect_ci(
            differences=np.asarray(
                differences,
                dtype=float,
            ),
            effect_metric=effect_metric,
            ci_level=ci_level,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    except Exception as exc:
        return unavailable_result(
            n_bootstrap,
            f"{type(exc).__name__}: {exc}",
            error=True,
        )

    if not isinstance(result, dict):
        return unavailable_result(
            n_bootstrap,
            "Format de retour V13.1 inattendu.",
            error=True,
        )

    try:
        low = float(result.get("ci_low", np.nan))
        high = float(result.get("ci_high", np.nan))
        n_valid = int(result.get("n_bootstrap_valid", -1))
        valid_rate = float(
            result.get("bootstrap_valid_rate", np.nan)
        )

    except (TypeError, ValueError, OverflowError) as exc:
        return unavailable_result(
            n_bootstrap,
            f"Résultat bootstrap invalide : {exc}",
            error=True,
        )

    if n_valid < 0 or n_valid > n_bootstrap:
        return unavailable_result(
            n_bootstrap,
            "Nombre de réplications valides incohérent.",
            error=True,
        )

    if not np.isfinite(valid_rate):
        return unavailable_result(
            n_bootstrap,
            "Taux de réplications valides non fini.",
            error=True,
        )

    expected_rate = n_valid / n_bootstrap

    if not np.isclose(
        valid_rate,
        expected_rate,
        atol=1e-8,
        rtol=1e-8,
    ):
        return unavailable_result(
            n_bootstrap,
            "Le taux valide ne correspond pas au compte.",
            error=True,
            n_valid=n_valid,
            valid_rate=valid_rate,
        )

    if not bool(result.get("ci_available", False)):
        return unavailable_result(
            n_bootstrap,
            result.get("ci_unavailable_reason")
            or "IC indisponible selon V13.1.",
            n_valid=n_valid,
            valid_rate=valid_rate,
        )

    if n_valid < minimum_valid_bootstrap(n_bootstrap):
        return unavailable_result(
            n_bootstrap,
            "Nombre insuffisant de réplications valides.",
            n_valid=n_valid,
            valid_rate=valid_rate,
        )

    if (
        not np.isfinite(low)
        or not np.isfinite(high)
        or low > high
    ):
        return unavailable_result(
            n_bootstrap,
            "Bornes de l'IC invalides.",
            error=True,
            n_valid=n_valid,
            valid_rate=valid_rate,
        )

    return {
        "ci_low": low,
        "ci_high": high,
        "ci_width": high - low,
        "ci_available": True,
        "ci_unavailable_reason": None,
        "bootstrap_error": False,
        "n_bootstrap_requested": int(n_bootstrap),
        "n_bootstrap_valid": n_valid,
        "bootstrap_valid_rate": valid_rate,
    }


# ============================================================
# GÉNÉRATION DES DIFFÉRENCES
# ============================================================

def generate_differences(
    n_participants,
    true_dz,
    family,
    seed,
):
    if n_participants < 2:
        raise ValueError("n_participants doit être >= 2.")

    rng = np.random.default_rng(seed)

    if family == "constant":
        raw_effect = float(true_dz)

        return {
            "differences": np.full(
                n_participants,
                raw_effect,
                dtype=float,
            ),
            "true_raw_effect": raw_effect,
            "true_dz": np.nan,
            "true_sd": 0.0,
        }

    true_sd = 1e-6 if family == "low_variance" else 1.0
    raw_effect = true_dz * true_sd

    if family == "normal":
        noise = rng.normal(
            0.0,
            true_sd,
            n_participants,
        )

    elif family == "skewed":
        noise = (
            rng.exponential(
                true_sd,
                n_participants,
            )
            - true_sd
        )

    elif family == "heavy_tail":
        df = 3
        noise = (
            rng.standard_t(df, n_participants)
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
                "Paramètres de la famille outlier invalides."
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
            [-1.0, 1.0],
            n_participants,
        )

        noise = (
            base
            + is_outlier * signs * amplitude
        )

    else:
        raise ValueError(f"Famille inconnue : {family}")

    return {
        "differences": raw_effect + noise,
        "true_raw_effect": float(raw_effect),
        "true_dz": float(true_dz),
        "true_sd": float(true_sd),
    }


def apply_missingness(differences, missing_rate, seed):
    if not 0 <= missing_rate < 1:
        raise ValueError("missing_rate doit être dans [0, 1).")

    if missing_rate == 0:
        return differences.copy(), 0

    rng = np.random.default_rng(seed)

    keep = rng.random(len(differences)) >= missing_rate

    return differences[keep], int((~keep).sum())


# ============================================================
# ESTIMANDS ET ESTIMATIONS
# ============================================================

def true_effect_for_metric(scenario, metric):
    if metric == "raw_mean_difference":
        return float(scenario["true_raw_effect"]), True

    if metric == "cohen_dz":
        if not np.isfinite(scenario["true_dz"]):
            return np.nan, False

        return float(scenario["true_dz"]), True

    raise ValueError(f"Métrique inconnue : {metric}")


def point_estimate(differences, metric):
    differences = np.asarray(differences, dtype=float)

    if len(differences) == 0:
        return np.nan

    mean = float(np.mean(differences))

    if metric == "raw_mean_difference":
        return mean

    if metric == "cohen_dz":
        if len(differences) < 2:
            return np.nan

        sd = float(np.std(differences, ddof=1))

        if not np.isfinite(sd) or sd == 0:
            return np.nan

        return mean / sd

    raise ValueError(f"Métrique inconnue : {metric}")


# ============================================================
# VALIDATION V13.1
# ============================================================

def call_v13_validation(
    differences,
    metric,
    min_effect,
    expected_direction,
    ci_level,
    n_bootstrap,
    seed,
):
    """
    Appelle validate_manipulation avec les arguments reconnus
    par sa signature.

    Le résultat de validation est obtenu directement depuis
    V13.1. Les arguments bootstrap sont fournis seulement si
    la signature les accepte.
    """

    try:
        signature = inspect.signature(
            v13.validate_manipulation
        )

        parameters = signature.parameters

        kwargs = {}

        candidate_values = {
            "differences": np.asarray(differences, dtype=float),
            "effect_metric": metric,
            "min_effect": min_effect,
            "expected_direction": expected_direction,
            "ci_level": ci_level,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
            "random_state": seed,
        }

        for name, value in candidate_values.items():
            if name in parameters:
                kwargs[name] = value

        result = v13.validate_manipulation(**kwargs)

        if isinstance(result, dict):
            for key in ("valide", "valid", "is_valid"):
                if key in result:
                    return bool(result[key]), None

        if isinstance(result, (bool, np.bool_)):
            return bool(result), None

        if hasattr(result, "valide"):
            return bool(result.valide), None

        if hasattr(result, "valid"):
            return bool(result.valid), None

        return None, (
            "Format de retour validate_manipulation "
            "non reconnu."
        )

    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def validation_status_from_ci(
    ci_low,
    ci_high,
    ci_available,
    min_effect,
    expected_direction,
):
    """
    Repli documenté si validate_manipulation ne peut pas être
    appelée avec une signature compatible.

    Cette règle correspond au critère directionnel convenu.
    """

    if not ci_available:
        return False

    if not np.isfinite(ci_low) or not np.isfinite(ci_high):
        return False

    if expected_direction == "control_gt_perturbed":
        return bool(ci_low >= min_effect)

    if expected_direction == "perturbed_gt_control":
        return bool(ci_high <= -min_effect)

    if expected_direction == "two_sided":
        return bool(
            ci_low >= min_effect
            or ci_high <= -min_effect
        )

    raise ValueError("Direction inconnue.")


# ============================================================
# SIMULATION INDIVIDUELLE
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
        n_participants,
        target_dz,
        family,
        simulation_seed,
    )

    observed, n_missing = apply_missingness(
        scenario["differences"],
        missing_rate,
        simulation_seed + 1,
    )

    rows = []

    for metric_index, metric in enumerate(METRICS):
        true_effect, estimand_defined = (
            true_effect_for_metric(scenario, metric)
        )

        bootstrap_seed = (
            simulation_seed + 100 + metric_index
        )

        if not estimand_defined:
            bootstrap = unavailable_result(
                n_bootstrap,
                "Estimand indéfini : variance vraie nulle.",
            )

        elif len(observed) < 2:
            bootstrap = unavailable_result(
                n_bootstrap,
                "Moins de deux participants observés.",
                n_valid=0,
                valid_rate=0.0,
            )

        else:
            bootstrap = call_v13_bootstrap(
                observed,
                metric,
                ci_level,
                n_bootstrap,
                bootstrap_seed,
            )

        estimate = point_estimate(observed, metric)

        if not estimand_defined:
            covered = np.nan
        elif bootstrap["ci_available"]:
            covered = bool(
                bootstrap["ci_low"]
                <= true_effect
                <= bootstrap["ci_high"]
            )
        else:
            covered = False

        min_effect = min_effects[metric]

        if not estimand_defined:
            valid = np.nan
            validation_error = None

        elif bootstrap["bootstrap_error"]:
            valid = False
            validation_error = (
                "Bootstrap en erreur : validation impossible."
            )

        else:
            valid, validation_error = call_v13_validation(
                observed,
                metric,
                min_effect,
                expected_direction,
                ci_level,
                n_bootstrap,
                bootstrap_seed,
            )

            if valid is None:
                valid = validation_status_from_ci(
                    bootstrap["ci_low"],
                    bootstrap["ci_high"],
                    bootstrap["ci_available"],
                    min_effect,
                    expected_direction,
                )

        rows.append({
            "n_participants_target": n_participants,
            "n_participants_observed": len(observed),
            "n_missing": n_missing,
            "missing_rate": missing_rate,
            "family": family,
            "target_dz": target_dz,
            "true_raw_effect": scenario["true_raw_effect"],
            "true_sd": scenario["true_sd"],
            "true_dz": scenario["true_dz"],
            "effect_metric": metric,
            "min_effect": min_effect,
            "expected_direction": expected_direction,
            "true_effect": true_effect,
            "estimand_defined": estimand_defined,
            "point_estimate": estimate,
            "ci_low": bootstrap["ci_low"],
            "ci_high": bootstrap["ci_high"],
            "ci_width": bootstrap["ci_width"],
            "ci_available": bootstrap["ci_available"],
            "ci_unavailable_reason": bootstrap[
                "ci_unavailable_reason"
            ],
            "bootstrap_error": bootstrap["bootstrap_error"],
            "validation_error": validation_error,
            "n_bootstrap_requested": bootstrap[
                "n_bootstrap_requested"
            ],
            "n_bootstrap_valid": bootstrap[
                "n_bootstrap_valid"
            ],
            "bootstrap_valid_rate": bootstrap[
                "bootstrap_valid_rate"
            ],
            "covered": covered,
            "valid": valid,
            "simulation_seed": simulation_seed,
            "bootstrap_seed": bootstrap_seed,
        })

    return rows


# ============================================================
# SYNTHÈSE MONTE CARLO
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
        family, n, target_dz, missing_rate, metric = keys

        defined = group.loc[
            group["estimand_defined"].astype(bool)
        ]

        undefined_count = len(group) - len(defined)

        available = defined.loc[
            defined["ci_available"].astype(bool)
        ]

        errors = int(
            defined["bootstrap_error"].astype(bool).sum()
        )

        n_defined = len(defined)
        n_available = len(available)
        n_unavailable = n_defined - n_available

        covered = int(
            defined["covered"].fillna(False).astype(bool).sum()
        )

        coverage_global = (
            covered / n_defined if n_defined else np.nan
        )

        coverage_conditional = (
            covered / n_available if n_available else np.nan
        )

        estimates = defined.dropna(
            subset=["point_estimate", "true_effect"]
        )

        estimation_errors = (
            estimates["point_estimate"]
            - estimates["true_effect"]
        )

        bias = safe_mean(estimation_errors)
        rmse = (
            float(np.sqrt(np.mean(estimation_errors**2)))
            if len(estimation_errors)
            else np.nan
        )

        widths = available["ci_width"]
        mean_width = safe_mean(widths)
        sd_width = safe_sd(widths)

        rows.append({
            "family": family,
            "n_participants": n,
            "target_dz": target_dz,
            "missing_rate": missing_rate,
            "effect_metric": metric,
            "min_effect": MIN_EFFECTS[metric],
            "n_simulations_total": len(group),
            "n_estimands_defined": n_defined,
            "n_estimands_undefined": undefined_count,
            "estimand_undefined_rate": (
                undefined_count / len(group)
            ),
            "n_ci_available": n_available,
            "n_ci_unavailable": n_unavailable,
            "n_bootstrap_errors": errors,
            "ci_unavailable_rate_among_defined": (
                n_unavailable / n_defined
                if n_defined else np.nan
            ),
            "bootstrap_error_rate_among_defined": (
                errors / n_defined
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
            "cv_ci_width": (
                sd_width / mean_width
                if np.isfinite(sd_width)
                and mean_width != 0
                else np.nan
            ),
            "mean_ci_low": safe_mean(available["ci_low"]),
            "mean_ci_high": safe_mean(available["ci_high"]),
            "mean_bootstrap_valid_rate": safe_mean(
                defined["bootstrap_valid_rate"]
            ),
            "valid_rate": safe_mean(
                defined["valid"]
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# STABILITÉ : JEUX DE DONNÉES FIXES, GRAINES VARIABLES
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
    rows = []

    for dataset_index in range(n_datasets):
        dataset_seed = seed + dataset_index * 100000

        scenario = generate_differences(
            n_participants,
            target_dz,
            family,
            dataset_seed,
        )

        observed, n_missing = apply_missingness(
            scenario["differences"],
            missing_rate,
            dataset_seed + 1,
        )

        for metric_index, metric in enumerate(METRICS):
            true_effect, defined = true_effect_for_metric(
                scenario,
                metric,
            )

            for seed_index in range(n_seeds):
                bootstrap_seed = (
                    dataset_seed
                    + 1000
                    + metric_index * 100000
                    + seed_index
                )

                if not defined:
                    result = unavailable_result(
                        n_bootstrap,
                        "Estimand indéfini.",
                    )

                elif len(observed) < 2:
                    result = unavailable_result(
                        n_bootstrap,
                        "Moins de deux observations.",
                        n_valid=0,
                        valid_rate=0.0,
                    )

                else:
                    result = call_v13_bootstrap(
                        observed,
                        metric,
                        ci_level,
                        n_bootstrap,
                        bootstrap_seed,
                    )

                if not defined:
                    valid = np.nan
                    validation_error = None

                elif result["bootstrap_error"]:
                    valid = False
                    validation_error = (
                        "Bootstrap en erreur."
                    )

                else:
                    valid, validation_error = (
                        call_v13_validation(
                            observed,
                            metric,
                            min_effects[metric],
                            expected_direction,
                            ci_level,
                            n_bootstrap,
                            bootstrap_seed,
                        )
                    )

                    if valid is None:
                        valid = validation_status_from_ci(
                            result["ci_low"],
                            result["ci_high"],
                            result["ci_available"],
                            min_effects[metric],
                            expected_direction,
                        )

                rows.append({
                    "family": family,
                    "n_participants": n_participants,
                    "target_dz": target_dz,
                    "true_dz": scenario["true_dz"],
                    "true_raw_effect": scenario[
                        "true_raw_effect"
                    ],
                    "missing_rate": missing_rate,
                    "dataset_index": dataset_index,
                    "dataset_seed": dataset_seed,
                    "seed_index": seed_index,
                    "effect_metric": metric,
                    "min_effect": min_effects[metric],
                    "estimand_defined": defined,
                    "n_participants_observed": len(observed),
                    "n_missing": n_missing,
                    "ci_low": result["ci_low"],
                    "ci_high": result["ci_high"],
                    "ci_width": result["ci_width"],
                    "ci_available": result["ci_available"],
                    "bootstrap_error": result[
                        "bootstrap_error"
                    ],
                    "validation_error": validation_error,
                    "n_bootstrap_valid": result[
                        "n_bootstrap_valid"
                    ],
                    "bootstrap_valid_rate": result[
                        "bootstrap_valid_rate"
                    ],
                    "valid": valid,
                    "bootstrap_seed": bootstrap_seed,
                })

    return pd.DataFrame(rows)


# ============================================================
# NIVEAU 1 : SYNTHÈSE PAR JEU DE DONNÉES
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
            n,
            target_dz,
            true_dz,
            raw_effect,
            missing_rate,
            dataset_index,
            dataset_seed,
            metric,
            defined,
        ) = keys

        if not bool(defined):
            rows.append({
                "family": family,
                "n_participants": n,
                "target_dz": target_dz,
                "true_dz": true_dz,
                "true_raw_effect": raw_effect,
                "missing_rate": missing_rate,
                "dataset_index": dataset_index,
                "dataset_seed": dataset_seed,
                "effect_metric": metric,
                "estimand_defined": False,
                "n_seeds_requested": len(group),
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
            })
            continue

        available = group.loc[
            group["ci_available"].astype(bool)
            & ~group["bootstrap_error"].astype(bool)
        ]

        n_seeds = len(group)
        n_available = len(available)

        n_errors = int(
            group["bootstrap_error"].astype(bool).sum()
        )

        widths = available["ci_width"]
        mean_width = safe_mean(widths)
        sd_width = safe_sd(widths)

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

        rows.append({
            "family": family,
            "n_participants": n,
            "target_dz": target_dz,
            "true_dz": true_dz,
            "true_raw_effect": raw_effect,
            "missing_rate": missing_rate,
            "dataset_index": dataset_index,
            "dataset_seed": dataset_seed,
            "effect_metric": metric,
            "estimand_defined": True,
            "n_seeds_requested": n_seeds,
            "n_ci_available": n_available,
            "n_bootstrap_errors": n_errors,
            "ci_available_rate": (
                n_available / n_seeds
                if n_seeds else np.nan
            ),
            "bootstrap_error_rate": (
                n_errors / n_seeds
                if n_seeds else np.nan
            ),
            "ci_low_sd": safe_sd(available["ci_low"]),
            "ci_high_sd": safe_sd(available["ci_high"]),
            "mean_ci_width": mean_width,
            "median_ci_width": safe_median(widths),
            "iqr_ci_width": safe_iqr(widths),
            "sd_ci_width": sd_width,
            "cv_ci_width": (
                sd_width / mean_width
                if np.isfinite(sd_width)
                and mean_width != 0
                else np.nan
            ),
            "valid_rate": valid_rate,
            "valid_status_agreement": agreement,
        })

    return pd.DataFrame(rows)


# ============================================================
# NIVEAU 2 : SYNTHÈSE ENTRE JEUX DE DONNÉES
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
            n,
            target_dz,
            true_dz,
            raw_effect,
            missing_rate,
            metric,
        ) = keys

        defined = group.loc[
            group["estimand_defined"].astype(bool)
        ]

        rows.append({
            "family": family,
            "n_participants": n,
            "target_dz": target_dz,
            "true_dz": true_dz,
            "true_raw_effect": raw_effect,
            "missing_rate": missing_rate,
            "effect_metric": metric,
            "n_datasets_total": len(group),
            "n_datasets_defined": len(defined),
            "estimand_undefined_rate": (
                1.0 - len(defined) / len(group)
                if len(group) else np.nan
            ),
            "mean_ci_available_rate": safe_mean(
                defined["ci_available_rate"]
            ),
            "sd_ci_available_rate": safe_sd(
                defined["ci_available_rate"]
            ),
            "mean_bootstrap_error_rate": safe_mean(
                defined["bootstrap_error_rate"]
            ),
            "sd_bootstrap_error_rate": safe_sd(
                defined["bootstrap_error_rate"]
            ),
            "mean_ci_low_sd": safe_mean(
                defined["ci_low_sd"]
            ),
            "median_ci_low_sd": safe_median(
                defined["ci_low_sd"]
            ),
            "mean_ci_high_sd": safe_mean(
                defined["ci_high_sd"]
            ),
            "median_ci_high_sd": safe_median(
                defined["ci_high_sd"]
            ),
            "mean_ci_width": safe_mean(
                defined["mean_ci_width"]
            ),
            "median_ci_width": safe_median(
                defined["mean_ci_width"]
            ),
            "iqr_dataset_mean_ci_width": safe_iqr(
                defined["mean_ci_width"]
            ),
            "mean_sd_ci_width": safe_mean(
                defined["sd_ci_width"]
            ),
            "median_sd_ci_width": safe_median(
                defined["sd_ci_width"]
            ),
            "mean_cv_ci_width": safe_mean(
                defined["cv_ci_width"]
            ),
            "median_cv_ci_width": safe_median(
                defined["cv_ci_width"]
            ),
            "mean_valid_rate": safe_mean(
                defined["valid_rate"]
            ),
            "sd_valid_rate": safe_sd(
                defined["valid_rate"]
            ),
            "median_valid_rate": safe_median(
                defined["valid_rate"]
            ),
            "mean_valid_status_agreement": safe_mean(
                defined["valid_status_agreement"]
            ),
            "iqr_valid_status_agreement": safe_iqr(
                defined["valid_status_agreement"]
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# ÉCRITURE PAR BLOCS
# ============================================================

def append_csv(rows, path, first_write):
    if not rows:
        return first_write

    pd.DataFrame(rows).to_csv(
        path,
        mode="w" if first_write else "a",
        header=first_write,
        index=False,
    )

    return False


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Audit Monte Carlo de V13.1."
    )

    parser.add_argument(
        "--module-path",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--n-simulations",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--stability-datasets",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--stability-seeds",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--ci-level",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--min-effect-raw-mean-difference",
        type=float,
        default=0.3,
    )

    parser.add_argument(
        "--min-effect-cohen-dz",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--expected-direction",
        choices=(
            "control_gt_perturbed",
            "perturbed_gt_control",
            "two_sided",
        ),
        default=EXPECTED_DIRECTION,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output-prefix",
        type=str,
        default="audit_v13_1",
    )

    args = parser.parse_args()
    validate_arguments(args)

    min_effects = {
        "raw_mean_difference": (
            args.min_effect_raw_mean_difference
        ),
        "cohen_dz": args.min_effect_cohen_dz,
    }

    imported_path = verify_imported_module(
        args.module_path
    )

    print("=" * 65)
    print("AUDIT MONTE CARLO — V13.1")
    print("=" * 65)
    print(f"Module utilisé : {imported_path}")
    print(f"Version : {v13.__version__}")
    print(f"Simulations/scénario : {args.n_simulations}")
    print(f"Bootstrap : {args.n_bootstrap}")
    print(f"Seuil brut : {min_effects['raw_mean_difference']}")
    print(f"Seuil dz : {min_effects['cohen_dz']}")
    print(f"Direction : {args.expected_direction}")
    print()

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    details_path = prefix.with_name(
        prefix.name + "_details.csv"
    )

    summary_path = prefix.with_name(
        prefix.name + "_summary.csv"
    )

    stability_details_path = prefix.with_name(
        prefix.name + "_stability_details.csv"
    )

    stability_dataset_path = prefix.with_name(
        prefix.name + "_stability_dataset_summary.csv"
    )

    stability_summary_path = prefix.with_name(
        prefix.name + "_stability_summary.csv"
    )

    # --------------------------------------------------------
    # 1. SIMULATIONS MONTE CARLO
    # --------------------------------------------------------

    print("Étape 1/4 : simulations Monte Carlo")

    if details_path.exists():
        details_path.unlink()

    pending = []
    first_write = True
    scenario_index = 0
    total_scenarios = (
        len(FAMILIES)
        * len(PARTICIPANT_SIZES)
        * len(TRUE_DZ_VALUES)
        * len(MISSING_RATES)
    )

    for family in FAMILIES:
        for n in PARTICIPANT_SIZES:
            for target_dz in TRUE_DZ_VALUES:
                for missing_rate in MISSING_RATES:

                    print(
                        f"Scénario {scenario_index + 1}/"
                        f"{total_scenarios} : "
                        f"{family}, n={n}, "
                        f"dz={target_dz}, "
                        f"missing={missing_rate}"
                    )

                    for simulation_index in range(
                        args.n_simulations
                    ):
                        simulation_seed = (
                            args.seed
                            + scenario_index * 10_000_000
                            + simulation_index
                        )

                        pending.extend(
                            run_one_simulation(
                                n_participants=n,
                                target_dz=target_dz,
                                family=family,
                                missing_rate=missing_rate,
                                ci_level=args.ci_level,
                                n_bootstrap=args.n_bootstrap,
                                simulation_seed=simulation_seed,
                                min_effects=min_effects,
                                expected_direction=(
                                    args.expected_direction
                                ),
                            )
                        )

                        if len(pending) >= 1000:
                            first_write = append_csv(
                                pending,
                                details_path,
                                first_write,
                            )
                            pending = []

                    scenario_index += 1

    append_csv(
        pending,
        details_path,
        first_write,
    )

    print("Étape 2/4 : synthèse Monte Carlo")

    details = pd.read_csv(details_path)

    summary = summarize_details(details)

    summary.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------------------------
    # 2. AUDIT DE STABILITÉ
    # --------------------------------------------------------

    print("Étape 3/4 : audit de stabilité bootstrap")

    stability_blocks = []

    for family in FAMILIES:
        for n in PARTICIPANT_SIZES:
            for target_dz in TRUE_DZ_VALUES:
                for missing_rate in MISSING_RATES:

                    stability_seed = (
                        args.seed
                        + n * 1000
                        + int(target_dz * 1000)
                        + int(missing_rate * 10000)
                    )

                    block = run_stability_audit(
                        n_datasets=args.stability_datasets,
                        n_seeds=args.stability_seeds,
                        n_participants=n,
                        target_dz=target_dz,
                        family=family,
                        missing_rate=missing_rate,
                        ci_level=args.ci_level,
                        n_bootstrap=args.n_bootstrap,
                        min_effects=min_effects,
                        expected_direction=(
                            args.expected_direction
                        ),
                        seed=stability_seed,
                    )

                    stability_blocks.append(block)

                    print(
                        f"Stabilité : {family}, "
                        f"n={n}, dz={target_dz}, "
                        f"missing={missing_rate}"
                    )

    stability = pd.concat(
        stability_blocks,
        ignore_index=True,
    )

    stability.to_csv(
        stability_details_path,
        index=False,
    )

    print("Étape 4/4 : synthèse de stabilité")

    dataset_summary = summarize_stability_per_dataset(
        stability
    )

    dataset_summary.to_csv(
        stability_dataset_path,
        index=False,
    )

    stability_summary = (
        summarize_stability_between_datasets(
            dataset_summary
        )
    )

    stability_summary.to_csv(
        stability_summary_path,
        index=False,
    )

    # --------------------------------------------------------
    # RAPPORT FINAL
    # --------------------------------------------------------

    print()
    print("=" * 65)
    print("AUDIT TERMINÉ")
    print("=" * 65)

    print(f"Détails Monte Carlo : {details_path}")
    print(f"Synthèse Monte Carlo : {summary_path}")
    print(f"Détails stabilité : {stability_details_path}")
    print(
        "Stabilité par jeu : "
        f"{stability_dataset_path}"
    )
    print(
        "Synthèse stabilité : "
        f"{stability_summary_path}"
    )

    total_errors = int(
        details["bootstrap_error"].astype(bool).sum()
    )

    total_defined = int(
        details["estimand_defined"].astype(bool).sum()
    )

    print()
    print(f"Nombre total de lignes : {len(details)}")
    print(f"Estimands définis : {total_defined}")
    print(f"Erreurs bootstrap : {total_errors}")

    if total_errors > 0:
        print(
            "ATTENTION : des erreurs techniques bootstrap "
            "ont été détectées. L'audit ne doit pas être "
            "considéré comme techniquement propre."
        )
    else:
        print(
            "Aucune erreur technique bootstrap enregistrée."
        )

    print()
    print("Synthèse Monte Carlo :")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
