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
V13_MIN_BOOTSTRAP = 1000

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

    if args.n_bootstrap < V13_MIN_BOOTSTRAP:
        raise ValueError(
            "--n-bootstrap doit être >= 1000, "
            "conformément à V13.1."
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
            "--ci-level doit être entre 0 et 1."
        )

    if args.min_effect_raw_mean_difference <= 0:
        raise ValueError(
            "Le seuil brut doit être positif."
        )

    if args.min_effect_cohen_dz <= 0:
        raise ValueError(
            "Le seuil Cohen dz doit être positif."
        )

    if args.seed < 0:
        raise ValueError(
            "--seed doit être >= 0."
        )


def verify_imported_module(expected_path=None):
    version = getattr(
        v13,
        "__version__",
        None,
    )

    if version != EXPECTED_VERSION:
        raise RuntimeError(
            f"Version importée : {version!r}; "
            f"version attendue : {EXPECTED_VERSION!r}."
        )

    imported_file = getattr(
        v13,
        "__file__",
        None,
    )

    if imported_file is None:
        raise RuntimeError(
            "Impossible de déterminer le chemin du module."
        )

    imported_path = Path(
        imported_file
    ).resolve()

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
        expected = Path(
            expected_path
        ).resolve()

    if imported_path != expected:
        raise RuntimeError(
            "Le fichier V13.1 importé ne correspond pas "
            "au fichier attendu.\n"
            f"Importé : {imported_path}\n"
            f"Attendu : {expected}"
        )

    if not hasattr(
        v13,
        "_bootstrap_effect_ci",
    ):
        raise RuntimeError(
            "_bootstrap_effect_ci est absent de V13.1."
        )

    if not hasattr(
        v13,
        "validate_manipulation",
    ):
        raise RuntimeError(
            "validate_manipulation est absent de V13.1."
        )

    if not hasattr(
        v13,
        "prepare_paired_data",
    ):
        raise RuntimeError(
            "prepare_paired_data est absent de V13.1."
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

    return (
        float(x.mean())
        if len(x)
        else np.nan
    )


def safe_median(values):
    x = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    return (
        float(x.median())
        if len(x)
        else np.nan
    )


def safe_sd(values):
    x = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    return (
        float(x.std(ddof=1))
        if len(x) > 1
        else np.nan
    )


def safe_iqr(values):
    x = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    if len(x) == 0:
        return np.nan

    return float(
        x.quantile(0.75)
        - x.quantile(0.25)
    )


def minimum_valid_bootstrap(n_bootstrap):
    return max(
        MIN_VALID_BOOTSTRAP,
        math.ceil(
            MIN_BOOTSTRAP_VALID_RATE
            * n_bootstrap
        ),
    )


# ============================================================
# RÉSULTAT INDISPONIBLE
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
        "n_bootstrap_requested": int(
            n_bootstrap
        ),
        "n_bootstrap_valid": n_valid,
        "bootstrap_valid_rate": valid_rate,
        "valid": False,
        "validation_error": None,
    }


# ============================================================
# CONSTRUCTION DU DATAFRAME V13.1
# ============================================================

def build_v13_dataframe(
    differences,
    missing_rate,
    seed,
):
    """
    Construit le DataFrame réellement attendu par V13.1.

    Pour chaque participant :

        control    = D_i
        perturbed  = 0

    donc :

        control - perturbed = D_i

    La MCAR est ensuite appliquée indépendamment
    aux observations des deux conditions.

    Cela permet de tester réellement le traitement
    des valeurs manquantes de prepare_paired_data().
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    n = len(differences)

    if n < 2:
        raise ValueError(
            "Il faut au moins deux participants."
        )

    if not 0 <= missing_rate < 1:
        raise ValueError(
            "missing_rate doit être dans [0, 1)."
        )

    participant = np.arange(
        n,
        dtype=int,
    )

    df = pd.DataFrame({
        "participant": np.concatenate(
            [participant, participant]
        ),
        "plasticity": (
            ["plasticity_control"] * n
            + ["plasticity_perturbed"] * n
        ),
        "plasticity_index": np.concatenate(
            [
                differences,
                np.zeros(
                    n,
                    dtype=float,
                ),
            ]
        ),
    })

    if missing_rate == 0:
        n_missing = 0

    else:
        rng = np.random.default_rng(seed)

        missing_mask = (
            rng.random(len(df))
            < missing_rate
        )

        df.loc[
            missing_mask,
            "plasticity_index",
        ] = np.nan

        n_missing = int(
            missing_mask.sum()
        )

    return df, n_missing


# ============================================================
# GÉNÉRATION DES DIFFÉRENCES VRAIES
# ============================================================

def generate_differences(
    n_participants,
    true_dz,
    family,
    seed,
):
    if n_participants < 2:
        raise ValueError(
            "n_participants doit être >= 2."
        )

    rng = np.random.default_rng(seed)

    if family == "constant":
        raw_effect = float(
            true_dz
        )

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

    true_sd = (
        1e-6
        if family == "low_variance"
        else 1.0
    )

    raw_effect = (
        true_dz * true_sd
    )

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
            rng.standard_t(
                df,
                n_participants,
            )
            * true_sd
            / np.sqrt(
                df / (df - 2)
            )
        )

    elif family == "outlier":
        probability = 0.02
        amplitude = 5.0 * true_sd

        base_variance = (
            true_sd**2
            - probability
            * amplitude**2
        )

        if base_variance <= 0:
            raise ValueError(
                "Paramètres de la famille "
                "outlier invalides."
            )

        base = rng.normal(
            0.0,
            np.sqrt(
                base_variance
            ),
            n_participants,
        )

        is_outlier = (
            rng.random(
                n_participants
            )
            < probability
        )

        signs = rng.choice(
            [-1.0, 1.0],
            n_participants,
        )

        noise = (
            base
            + is_outlier
            * signs
            * amplitude
        )

    else:
        raise ValueError(
            f"Famille inconnue : {family}"
        )

    return {
        "differences": (
            raw_effect + noise
        ),
        "true_raw_effect": float(
            raw_effect
        ),
        "true_dz": float(
            true_dz
        ),
        "true_sd": float(
            true_sd
        ),
    }


# ============================================================
# EXTRACTION DES DIFFÉRENCES OBSERVÉES V13.1
# ============================================================

def extract_observed_differences(
    df,
    min_valid_per_condition=1,
):
    """
    Utilise prepare_paired_data() de V13.1 afin que
    les données effectivement analysées par l'audit
    soient exactement celles retenues par V13.1.
    """

    paired, report = (
        v13.prepare_paired_data(
            df,
            plasticity_col=(
                "plasticity_index"
            ),
            group_col=(
                "plasticity"
            ),
            participant_col=(
                "participant"
            ),
            nan_policy="omit_trials",
            min_valid_per_condition=(
                min_valid_per_condition
            ),
        )
    )

    if (
        "participant"
        not in paired.columns
        or "plasticity"
        not in paired.columns
        or "delta"
        not in paired.columns
    ):
        raise RuntimeError(
            "Structure de sortie "
            "prepare_paired_data() "
            "incompatible avec l'audit."
        )

    control = (
        paired.loc[
            paired["plasticity"]
            == "plasticity_control",
            [
                "participant",
                "delta",
            ],
        ]
        .rename(
            columns={
                "delta": "control"
            }
        )
    )

    perturbed = (
        paired.loc[
            paired["plasticity"]
            == "plasticity_perturbed",
            [
                "participant",
                "delta",
            ],
        ]
        .rename(
            columns={
                "delta": "perturbed"
            }
        )
    )

    merged = control.merge(
        perturbed,
        on="participant",
        how="inner",
    )

    if len(merged) == 0:
        return (
            np.asarray(
                [],
                dtype=float,
            ),
            report,
        )

    differences = (
        merged["control"]
        .to_numpy(
            dtype=float
        )
        - merged["perturbed"]
        .to_numpy(
            dtype=float
        )
    )

    differences = differences[
        np.isfinite(
            differences
        )
    ]

    return differences, report


# ============================================================
# ESTIMANDS
# ============================================================

def true_effect_for_metric(
    scenario,
    metric,
):
    if metric == "raw_mean_difference":
        return (
            float(
                scenario[
                    "true_raw_effect"
                ]
            ),
            True,
        )

    if metric == "cohen_dz":
        if not np.isfinite(
            scenario["true_dz"]
        ):
            return (
                np.nan,
                False,
            )

        return (
            float(
                scenario["true_dz"]
            ),
            True,
        )

    raise ValueError(
        f"Métrique inconnue : {metric}"
    )


# ============================================================
# VALIDATION DIRECTE V13.1
# ============================================================

def call_v13_validation(
    df,
    metric,
    min_effect,
    expected_direction,
    ci_level,
    n_bootstrap,
    seed,
):
    """
    Appel direct de validate_manipulation() avec
    la signature exacte de V13.1.

    Aucun inspect.signature() ni mécanisme
    d'adaptation dynamique n'est utilisé.

    Le bootstrap est donc exécuté une seule fois
    par validation.
    """

    try:
        result = (
            v13.validate_manipulation(
                df=df,
                plasticity_col=(
                    "plasticity_index"
                ),
                group_col=(
                    "plasticity"
                ),
                participant_col=(
                    "participant"
                ),
                min_effect=min_effect,
                effect_metric=metric,
                expected_direction=(
                    expected_direction
                ),
                nan_policy="omit_trials",
                min_valid_per_condition=1,
                ci_level=ci_level,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        )

    except Exception as exc:
        return None, {
            "validation_error": (
                f"{type(exc).__name__}: {exc}"
            ),
            "result": None,
        }

    if not isinstance(
        result,
        dict,
    ):
        return None, {
            "validation_error": (
                "validate_manipulation() "
                "n'a pas retourné un dictionnaire."
            ),
            "result": None,
        }

    if "valide" not in result:
        return None, {
            "validation_error": (
                "Clé 'valide' absente "
                "du résultat V13.1."
            ),
            "result": result,
        }

    return (
        bool(
            result["valide"]
        ),
        {
            "validation_error": None,
            "result": result,
        },
    )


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
        n_participants=(
            n_participants
        ),
        true_dz=target_dz,
        family=family,
        seed=simulation_seed,
    )

    df, n_missing = (
        build_v13_dataframe(
            scenario["differences"],
            missing_rate=(
                missing_rate
            ),
            seed=(
                simulation_seed
                + 1
            ),
        )
    )

    rows = []

    for metric_index, metric in enumerate(
        METRICS
    ):
        true_effect, estimand_defined = (
            true_effect_for_metric(
                scenario,
                metric,
            )
        )

        validation_seed = (
            simulation_seed
            + 100
            + metric_index
        )

        observed = np.asarray(
            [],
            dtype=float,
        )

        prepare_error = None

        try:
            observed, prepare_report = (
                extract_observed_differences(
                    df
                )
            )

        except Exception as exc:
            prepare_report = {}
            prepare_error = (
                f"{type(exc).__name__}: "
                f"{exc}"
            )

        n_observed = len(
            observed
        )

        point = np.nan
        ci_low = np.nan
        ci_high = np.nan
        ci_width = np.nan
        ci_available = False
        ci_reason = None
        bootstrap_error = False
        validation_error = (
            prepare_error
        )
        valid = np.nan
        n_bootstrap_valid = np.nan
        bootstrap_valid_rate = np.nan

        if not estimand_defined:
            ci_reason = (
                "Estimand indéfini : "
                "variance vraie nulle."
            )

        elif prepare_error is not None:
            validation_error = prepare_error

        elif n_observed < 2:
            ci_reason = (
                "Moins de deux participants "
                "appariés observés."
            )

            validation_error = (
                "Validation V13.1 impossible : "
                "moins de deux participants "
                "appariés observés."
            )

            valid = False

            n_bootstrap_valid = 0
            bootstrap_valid_rate = 0.0

        else:
            validation_valid, validation_info = (
                call_v13_validation(
                    df=df,
                    metric=metric,
                    min_effect=(
                        min_effects[
                            metric
                        ]
                    ),
                    expected_direction=(
                        expected_direction
                    ),
                    ci_level=ci_level,
                    n_bootstrap=(
                        n_bootstrap
                    ),
                    seed=(
                        validation_seed
                    ),
                )
            )

            validation_error = (
                validation_info[
                    "validation_error"
                ]
            )

            result = (
                validation_info[
                    "result"
                ]
            )

            if result is not None:
                point = float(
                    result.get(
                        "effect_value",
                        np.nan,
                    )
                )

                ci_low = float(
                    result.get(
                        "ci_low",
                        np.nan,
                    )
                )

                ci_high = float(
                    result.get(
                        "ci_high",
                        np.nan,
                    )
                )

                ci_available = bool(
                    result.get(
                        "ci_available",
                        False,
                    )
                )

                ci_reason = (
                    result.get(
                        "ci_unavailable_reason"
                    )
                )

                n_bootstrap_valid = (
                    result.get(
                        "n_bootstrap_valid",
                        np.nan,
                    )
                )

                bootstrap_valid_rate = (
                    result.get(
                        "bootstrap_valid_rate",
                        np.nan,
                    )
                )

                if (
                    ci_available
                    and np.isfinite(
                        ci_low
                    )
                    and np.isfinite(
                        ci_high
                    )
                ):
                    ci_width = (
                        ci_high
                        - ci_low
                    )

                valid = bool(
                    result.get(
                        "valide",
                        False,
                    )
                )

                bootstrap_error = (
                    validation_error
                    is not None
                )

            else:
                valid = False
                bootstrap_error = (
                    validation_error
                    is not None
                )

        if not estimand_defined:
            covered = np.nan

        elif (
            ci_available
            and np.isfinite(
                true_effect
            )
            and np.isfinite(
                ci_low
            )
            and np.isfinite(
                ci_high
            )
        ):
            covered = bool(
                ci_low
                <= true_effect
                <= ci_high
            )

        else:
            covered = False

        rows.append({
            "n_participants_target": (
                n_participants
            ),
            "n_participants_observed": (
                n_observed
            ),
            "n_missing": (
                n_missing
            ),
            "n_missing_rate_realized": (
                n_missing
                / len(df)
                if len(df)
                else np.nan
            ),
            "missing_rate": (
                missing_rate
            ),
            "family": family,
            "target_dz": (
                target_dz
            ),
            "true_raw_effect": (
                scenario[
                    "true_raw_effect"
                ]
            ),
            "true_sd": (
                scenario[
                    "true_sd"
                ]
            ),
            "true_dz": (
                scenario[
                    "true_dz"
                ]
            ),
            "effect_metric": metric,
            "min_effect": (
                min_effects[
                    metric
                ]
            ),
            "expected_direction": (
                expected_direction
            ),
            "true_effect": (
                true_effect
            ),
            "estimand_defined": (
                estimand_defined
            ),
            "point_estimate": (
                point
            ),
            "ci_low": (
                ci_low
            ),
            "ci_high": (
                ci_high
            ),
            "ci_width": (
                ci_width
            ),
            "ci_available": (
                ci_available
            ),
            "ci_unavailable_reason": (
                ci_reason
            ),
            "bootstrap_error": (
                bootstrap_error
            ),
            "validation_error": (
                validation_error
            ),
            "n_bootstrap_requested": (
                n_bootstrap
            ),
            "n_bootstrap_valid": (
                n_bootstrap_valid
            ),
            "bootstrap_valid_rate": (
                bootstrap_valid_rate
            ),
            "covered": (
                covered
            ),
            "valid": (
                valid
            ),
            "simulation_seed": (
                simulation_seed
            ),
            "bootstrap_seed": (
                validation_seed
            ),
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
        (
            family,
            n,
            target_dz,
            missing_rate,
            metric,
        ) = keys

        defined = group.loc[
            group[
                "estimand_defined"
            ].astype(bool)
        ]

        undefined_count = (
            len(group)
            - len(defined)
        )

        available = defined.loc[
            defined[
                "ci_available"
            ].astype(bool)
        ]

        errors = int(
            defined[
                "bootstrap_error"
            ].astype(bool).sum()
        )

        validation_errors = int(
            defined[
                "validation_error"
            ].notna().sum()
        )

        n_defined = len(
            defined
        )

        n_available = len(
            available
        )

        n_unavailable = (
            n_defined
            - n_available
        )

        covered = int(
            defined[
                "covered"
            ]
            .fillna(False)
            .astype(bool)
            .sum()
        )

        coverage_global = (
            covered / n_defined
            if n_defined
            else np.nan
        )

        coverage_conditional = (
            covered / n_available
            if n_available
            else np.nan
        )

        estimates = (
            defined.dropna(
                subset=[
                    "point_estimate",
                    "true_effect",
                ]
            )
        )

        estimation_errors = (
            estimates[
                "point_estimate"
            ]
            - estimates[
                "true_effect"
            ]
        )

        bias = safe_mean(
            estimation_errors
        )

        rmse = (
            float(
                np.sqrt(
                    np.mean(
                        estimation_errors**2
                    )
                )
            )
            if len(
                estimation_errors
            )
            else np.nan
        )

        widths = (
            available[
                "ci_width"
            ]
        )

        mean_width = (
            safe_mean(widths)
        )

        sd_width = (
            safe_sd(widths)
        )

        rows.append({
            "family": family,
            "n_participants": n,
            "target_dz": target_dz,
            "missing_rate": (
                missing_rate
            ),
            "effect_metric": metric,
            "min_effect": (
                MIN_EFFECTS[
                    metric
                ]
            ),
            "n_simulations_total": (
                len(group)
            ),
            "n_estimands_defined": (
                n_defined
            ),
            "n_estimands_undefined": (
                undefined_count
            ),
            "estimand_undefined_rate": (
                undefined_count
                / len(group)
                if len(group)
                else np.nan
            ),
            "n_ci_available": (
                n_available
            ),
            "n_ci_unavailable": (
                n_unavailable
            ),
            "n_bootstrap_errors": (
                errors
            ),
            "n_validation_errors": (
                validation_errors
            ),
            "ci_unavailable_rate_among_defined": (
                n_unavailable
                / n_defined
                if n_defined
                else np.nan
            ),
            "bootstrap_error_rate_among_defined": (
                errors
                / n_defined
                if n_defined
                else np.nan
            ),
            "validation_error_rate_among_defined": (
                validation_errors
                / n_defined
                if n_defined
                else np.nan
            ),
            "coverage_global_defined": (
                coverage_global
            ),
            "coverage_when_ci_available": (
                coverage_conditional
            ),
            "bias": bias,
            "rmse": rmse,
            "mean_ci_width": (
                mean_width
            ),
            "median_ci_width": (
                safe_median(widths)
            ),
            "iqr_ci_width": (
                safe_iqr(widths)
            ),
            "sd_ci_width": (
                sd_width
            ),
            "cv_ci_width": (
                sd_width
                / mean_width
                if np.isfinite(
                    sd_width
                )
                and mean_width != 0
                else np.nan
            ),
            "mean_ci_low": (
                safe_mean(
                    available[
                        "ci_low"
                    ]
                )
            ),
            "mean_ci_high": (
                safe_mean(
                    available[
                        "ci_high"
                    ]
                )
            ),
            "mean_bootstrap_valid_rate": (
                safe_mean(
                    defined[
                        "bootstrap_valid_rate"
                    ]
                )
            ),
            "valid_rate": (
                safe_mean(
                    defined[
                        "valid"
                    ]
                )
            ),
        })

    return pd.DataFrame(
        rows
    )


# ============================================================
# STABILITÉ :
# JEUX DE DONNÉES FIXES,
# GRAINES BOOTSTRAP VARIABLES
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

    for dataset_index in range(
        n_datasets
    ):
        dataset_seed = (
            seed
            + dataset_index
            * 100000
        )

        scenario = (
            generate_differences(
                n_participants=(
                    n_participants
                ),
                true_dz=(
                    target_dz
                ),
                family=family,
                seed=(
                    dataset_seed
                ),
            )
        )

        df, n_missing = (
            build_v13_dataframe(
                scenario[
                    "differences"
                ],
                missing_rate=(
                    missing_rate
                ),
                seed=(
                    dataset_seed
                    + 1
                ),
            )
        )

        observed, prepare_error = (
            extract_observed_differences(
                df
            )
        )

        n_observed = len(
            observed
        )

        for metric_index, metric in enumerate(
            METRICS
        ):
            true_effect, defined = (
                true_effect_for_metric(
                    scenario,
                    metric,
                )
            )

            for seed_index in range(
                n_seeds
            ):
                bootstrap_seed = (
                    dataset_seed
                    + 1000
                    + metric_index
                    * 100000
                    + seed_index
                )

                ci_low = np.nan
                ci_high = np.nan
                ci_width = np.nan
                ci_available = False
                ci_reason = None
                bootstrap_error = False
                validation_error = (
                    prepare_error
                )
                valid = np.nan
                n_bootstrap_valid = (
                    np.nan
                )
                bootstrap_valid_rate = (
                    np.nan
                )

                if not defined:
                    ci_reason = (
                        "Estimand indéfini."
                    )

                elif prepare_error is not None:
                    pass

                elif n_observed < 2:
                    ci_reason = (
                        "Moins de deux "
                        "participants "
                        "appariés observés."
                    )

                    validation_error = (
                        "Validation V13.1 "
                        "impossible : moins "
                        "de deux participants "
                        "appariés observés."
                    )

                    valid = False
                    n_bootstrap_valid = 0
                    bootstrap_valid_rate = (
                        0.0
                    )

                else:
                    validation_valid, info = (
                        call_v13_validation(
                            df=df,
                            metric=metric,
                            min_effect=(
                                min_effects[
                                    metric
                                ]
                            ),
                            expected_direction=(
                                expected_direction
                            ),
                            ci_level=(
                                ci_level
                            ),
                            n_bootstrap=(
                                n_bootstrap
                            ),
                            seed=(
                                bootstrap_seed
                            ),
                        )
                    )

                    validation_error = (
                        info[
                            "validation_error"
                        ]
                    )

                    result = (
                        info[
                            "result"
                        ]
                    )

                    if result is not None:
                        ci_low = float(
                            result.get(
                                "ci_low",
                                np.nan,
                            )
                        )

                        ci_high = float(
                            result.get(
                                "ci_high",
                                np.nan,
                            )
                        )

                        ci_available = bool(
                            result.get(
                                "ci_available",
                                False,
                            )
                        )

                        ci_reason = (
                            result.get(
                                "ci_unavailable_reason"
                            )
                        )

                        n_bootstrap_valid = (
                            result.get(
                                "n_bootstrap_valid",
                                np.nan,
                            )
                        )

                        bootstrap_valid_rate = (
                            result.get(
                                "bootstrap_valid_rate",
                                np.nan,
                            )
                        )

                        if (
                            ci_available
                            and np.isfinite(
                                ci_low
                            )
                            and np.isfinite(
                                ci_high
                            )
                        ):
                            ci_width = (
                                ci_high
                                - ci_low
                            )

                        valid = bool(
                            result.get(
                                "valide",
                                False,
                            )
                        )

                        bootstrap_error = (
                            validation_error
                            is not None
                        )

                    else:
                        valid = False
                        bootstrap_error = (
                            validation_error
                            is not None
                        )

                rows.append({
                    "family": family,
                    "n_participants": (
                        n_participants
                    ),
                    "target_dz": (
                        target_dz
                    ),
                    "true_dz": (
                        scenario[
                            "true_dz"
                        ]
                    ),
                    "true_raw_effect": (
                        scenario[
                            "true_raw_effect"
                        ]
                    ),
                    "missing_rate": (
                        missing_rate
                    ),
                    "n_missing": (
                        n_missing
                    ),
                    "n_missing_rate_realized": (
                        n_missing
                        / len(df)
                        if len(df)
                        else np.nan
                    ),
                    "dataset_index": (
                        dataset_index
                    ),
                    "dataset_seed": (
                        dataset_seed
                    ),
                    "n_participants_observed": (
                        n_observed
                    ),
                    "seed_index": (
                        seed_index
                    ),
                    "effect_metric": (
                        metric
                    ),
                    "min_effect": (
                        min_effects[
                            metric
                        ]
                    ),
                    "estimand_defined": (
                        defined
                    ),
                    "ci_low": (
                        ci_low
                    ),
                    "ci_high": (
                        ci_high
                    ),
                    "ci_width": (
                        ci_width
                    ),
                    "ci_available": (
                        ci_available
                    ),
                    "ci_unavailable_reason": (
                        ci_reason
                    ),
                    "bootstrap_error": (
                        bootstrap_error
                    ),
                    "validation_error": (
                        validation_error
                    ),
                    "n_bootstrap_valid": (
                        n_bootstrap_valid
                    ),
                    "bootstrap_valid_rate": (
                        bootstrap_valid_rate
                    ),
                    "valid": (
                        valid
                    ),
                    "bootstrap_seed": (
                        bootstrap_seed
                    ),
                })

    return pd.DataFrame(
        rows
    )


# ============================================================
# NIVEAU 1 :
# SYNTHÈSE PAR JEU DE DONNÉES
# ============================================================

def summarize_stability_per_dataset(
    stability
):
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

        if not bool(
            defined
        ):
            rows.append({
                "family": family,
                "n_participants": n,
                "target_dz": target_dz,
                "true_dz": true_dz,
                "true_raw_effect": (
                    raw_effect
                ),
                "missing_rate": (
                    missing_rate
                ),
                "dataset_index": (
                    dataset_index
                ),
                "dataset_seed": (
                    dataset_seed
                ),
                "effect_metric": (
                    metric
                ),
                "estimand_defined": False,
                "n_seeds_requested": (
                    len(group)
                ),
                "n_ci_available": 0,
                "n_bootstrap_errors": 0,
                "n_validation_errors": 0,
                "ci_available_rate": (
                    np.nan
                ),
                "bootstrap_error_rate": (
                    np.nan
                ),
                "validation_error_rate": (
                    np.nan
                ),
                "ci_low_sd": np.nan,
                "ci_high_sd": np.nan,
                "mean_ci_width": np.nan,
                "median_ci_width": np.nan,
                "iqr_ci_width": np.nan,
                "sd_ci_width": np.nan,
                "cv_ci_width": np.nan,
                "valid_rate": np.nan,
                "valid_status_agreement": (
                    np.nan
                ),
            })

            continue

        available = group.loc[
            group[
                "ci_available"
            ].astype(bool)
            & ~group[
                "bootstrap_error"
            ].astype(bool)
        ]

        n_seeds = len(
            group
        )

        n_available = len(
            available
        )

        n_errors = int(
            group[
                "bootstrap_error"
            ].astype(bool).sum()
        )

        n_validation_errors = int(
            group[
                "validation_error"
            ].notna().sum()
        )

        widths = (
            available[
                "ci_width"
            ]
        )

        mean_width = (
            safe_mean(widths)
        )

        sd_width = (
            safe_sd(widths)
        )

        valid_values = (
            group[
                "valid"
            ]
            .dropna()
            .astype(bool)
        )

        if len(
            valid_values
        ):
            valid_rate = float(
                valid_values.mean()
            )

            agreement = max(
                valid_rate,
                1.0
                - valid_rate,
            )

        else:
            valid_rate = (
                np.nan
            )
            agreement = (
                np.nan
            )

        rows.append({
            "family": family,
            "n_participants": n,
            "target_dz": target_dz,
            "true_dz": true_dz,
            "true_raw_effect": (
                raw_effect
            ),
            "missing_rate": (
                missing_rate
            ),
            "dataset_index": (
                dataset_index
            ),
            "dataset_seed": (
                dataset_seed
            ),
            "effect_metric": (
                metric
            ),
            "estimand_defined": True,
            "n_seeds_requested": (
                n_seeds
            ),
            "n_ci_available": (
                n_available
            ),
            "n_bootstrap_errors": (
                n_errors
            ),
            "n_validation_errors": (
                n_validation_errors
            ),
            "ci_available_rate": (
                n_available
                / n_seeds
                if n_seeds
                else np.nan
            ),
            "bootstrap_error_rate": (
                n_errors
                / n_seeds
                if n_seeds
                else np.nan
            ),
            "validation_error_rate": (
                n_validation_errors
                / n_seeds
                if n_seeds
                else np.nan
            ),
            "ci_low_sd": (
                safe_sd(
                    available[
                        "ci_low"
                    ]
                )
            ),
            "ci_high_sd": (
                safe_sd(
                    available[
                        "ci_high"
                    ]
                )
            ),
            "mean_ci_width": (
                mean_width
            ),
            "median_ci_width": (
                safe_median(
                    widths
                )
            ),
            "iqr_ci_width": (
                safe_iqr(
                    widths
                )
            ),
            "sd_ci_width": (
                sd_width
            ),
            "cv_ci_width": (
                sd_width
                / mean_width
                if np.isfinite(
                    sd_width
                )
                and mean_width != 0
                else np.nan
            ),
            "valid_rate": (
                valid_rate
            ),
            "valid_status_agreement": (
                agreement
            ),
        })

    return pd.DataFrame(
        rows
    )


# ============================================================
# NIVEAU 2 :
# SYNTHÈSE ENTRE JEUX DE DONNÉES
# ============================================================

def summarize_stability_between_datasets(
    dataset_summary
):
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

    for keys, group in (
        dataset_summary.groupby(
            grouping,
            dropna=False,
        )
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
            group[
                "estimand_defined"
            ].astype(bool)
        ]

        rows.append({
            "family": family,
            "n_participants": n,
            "target_dz": (
                target_dz
            ),
            "true_dz": (
                true_dz
            ),
            "true_raw_effect": (
                raw_effect
            ),
            "missing_rate": (
                missing_rate
            ),
            "effect_metric": (
                metric
            ),
            "n_datasets_total": (
                len(group)
            ),
            "n_datasets_defined": (
                len(defined)
            ),
            "estimand_undefined_rate": (
                1.0
                - len(defined)
                / len(group)
                if len(group)
                else np.nan
            ),
            "mean_ci_available_rate": (
                safe_mean(
                    defined[
                        "ci_available_rate"
                    ]
                )
            ),
            "sd_ci_available_rate": (
                safe_sd(
                    defined[
                        "ci_available_rate"
                    ]
                )
            ),
            "mean_bootstrap_error_rate": (
                safe_mean(
                    defined[
                        "bootstrap_error_rate"
                    ]
                )
            ),
            "sd_bootstrap_error_rate": (
                safe_sd(
                    defined[
                        "bootstrap_error_rate"
                    ]
                )
            ),
            "mean_validation_error_rate": (
                safe_mean(
                    defined[
                        "validation_error_rate"
                    ]
                )
            ),
            "sd_validation_error_rate": (
                safe_sd(
                    defined[
                        "validation_error_rate"
                    ]
                )
            ),
            "mean_ci_low_sd": (
                safe_mean(
                    defined[
                        "ci_low_sd"
                    ]
                )
            ),
            "median_ci_low_sd": (
                safe_median(
                    defined[
                        "ci_low_sd"
                    ]
                )
            ),
            "mean_ci_high_sd": (
                safe_mean(
                    defined[
                        "ci_high_sd"
                    ]
                )
            ),
            "median_ci_high_sd": (
                safe_median(
                    defined[
                        "ci_high_sd"
                    ]
                )
            ),
            "mean_ci_width": (
                safe_mean(
                    defined[
                        "mean_ci_width"
                    ]
                )
            ),
            "median_ci_width": (
                safe_median(
                    defined[
                        "mean_ci_width"
                    ]
                )
            ),
            "iqr_dataset_mean_ci_width": (
                safe_iqr(
                    defined[
                        "mean_ci_width"
                    ]
                )
            ),
            "mean_sd_ci_width": (
                safe_mean(
                    defined[
                        "sd_ci_width"
                    ]
                )
            ),
            "median_sd_ci_width": (
                safe_median(
                    defined[
                        "sd_ci_width"
                    ]
                )
            ),
            "mean_cv_ci_width": (
                safe_mean(
                    defined[
                        "cv_ci_width"
                    ]
                )
            ),
            "median_cv_ci_width": (
                safe_median(
                    defined[
                        "cv_ci_width"
                    ]
                )
            ),
            "mean_valid_rate": (
                safe_mean(
                    defined[
                        "valid_rate"
                    ]
                )
            ),
            "sd_valid_rate": (
                safe_sd(
                    defined[
                        "valid_rate"
                    ]
                )
            ),
            "median_valid_rate": (
                safe_median(
                    defined[
                        "valid_rate"
                    ]
                )
            ),
            "mean_valid_status_agreement": (
                safe_mean(
                    defined[
                        "valid_status_agreement"
                    ]
                )
            ),
            "iqr_valid_status_agreement": (
                safe_iqr(
                    defined[
                        "valid_status_agreement"
                    ]
                )
            ),
        })

    return pd.DataFrame(
        rows
    )


# ============================================================
# ÉCRITURE PAR BLOCS
# ============================================================

def append_csv(
    rows,
    path,
    first_write,
):
    if not rows:
        return first_write

    pd.DataFrame(
        rows
    ).to_csv(
        path,
        mode=(
            "w"
            if first_write
            else "a"
        ),
        header=first_write,
        index=False,
    )

    return False


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Audit Monte Carlo de V13.1."
        )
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

    validate_arguments(
        args
    )

    min_effects = {
        "raw_mean_difference": (
            args.min_effect_raw_mean_difference
        ),
        "cohen_dz": (
            args.min_effect_cohen_dz
        ),
    }

    imported_path = (
        verify_imported_module(
            args.module_path
        )
    )

    print("=" * 65)
    print(
        "AUDIT MONTE CARLO — V13.1"
    )
    print("=" * 65)
    print(
        f"Module utilisé : "
        f"{imported_path}"
    )
    print(
        f"Version : "
        f"{v13.__version__}"
    )
    print(
        f"Simulations/scénario : "
        f"{args.n_simulations}"
    )
    print(
        f"Bootstrap : "
        f"{args.n_bootstrap}"
    )
    print(
        "Seuil brut : "
        f"{min_effects['raw_mean_difference']}"
    )
    print(
        "Seuil dz : "
        f"{min_effects['cohen_dz']}"
    )
    print(
        f"Direction : "
        f"{args.expected_direction}"
    )
    print(
        "Traitement des NaN : "
        "V13.1 / omit_trials"
    )
    print()

    prefix = Path(
        args.output_prefix
    )

    prefix.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    details_path = (
        prefix.with_name(
            prefix.name
            + "_details.csv"
        )
    )

    summary_path = (
        prefix.with_name(
            prefix.name
            + "_summary.csv"
        )
    )

    stability_details_path = (
        prefix.with_name(
            prefix.name
            + "_stability_details.csv"
        )
    )

    stability_dataset_path = (
        prefix.with_name(
            prefix.name
            + "_stability_dataset_summary.csv"
        )
    )

    stability_summary_path = (
        prefix.with_name(
            prefix.name
            + "_stability_summary.csv"
        )
    )

    # --------------------------------------------------------
    # 1. SIMULATIONS MONTE CARLO
    # --------------------------------------------------------

    print(
        "Étape 1/4 : "
        "simulations Monte Carlo"
    )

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
                        f"Scénario "
                        f"{scenario_index + 1}/"
                        f"{total_scenarios} : "
                        f"{family}, "
                        f"n={n}, "
                        f"dz={target_dz}, "
                        f"missing="
                        f"{missing_rate}"
                    )

                    for simulation_index in range(
                        args.n_simulations
                    ):
                        simulation_seed = (
                            args.seed
                            + scenario_index
                            * 10_000_000
                            + simulation_index
                        )

                        pending.extend(
                            run_one_simulation(
                                n_participants=n,
                                target_dz=target_dz,
                                family=family,
                                missing_rate=(
                                    missing_rate
                                ),
                                ci_level=(
                                    args.ci_level
                                ),
                                n_bootstrap=(
                                    args.n_bootstrap
                                ),
                                simulation_seed=(
                                    simulation_seed
                                ),
                                min_effects=(
                                    min_effects
                                ),
                                expected_direction=(
                                    args.expected_direction
                                ),
                            )
                        )

                        if len(
                            pending
                        ) >= 1000:
                            first_write = (
                                append_csv(
                                    pending,
                                    details_path,
                                    first_write,
                                )
                            )

                            pending = []

                    scenario_index += 1

    append_csv(
        pending,
        details_path,
        first_write,
    )

    print(
        "Étape 2/4 : "
        "synthèse Monte Carlo"
    )

    details = pd.read_csv(
        details_path
    )

    summary = (
        summarize_details(
            details
        )
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------------------------
    # 2. AUDIT DE STABILITÉ
    # --------------------------------------------------------

    print(
        "Étape 3/4 : "
        "audit de stabilité bootstrap"
    )

    stability_blocks = []

    for family in FAMILIES:
        for n in PARTICIPANT_SIZES:
            for target_dz in TRUE_DZ_VALUES:
                for missing_rate in MISSING_RATES:

                    stability_seed = (
                        args.seed
                        + n * 1000
                        + int(
                            target_dz
                            * 1000
                        )
                        + int(
                            missing_rate
                            * 10000
                        )
                    )

                    block = (
                        run_stability_audit(
                            n_datasets=(
                                args.stability_datasets
                            ),
                            n_seeds=(
                                args.stability_seeds
                            ),
                            n_participants=n,
                            target_dz=(
                                target_dz
                            ),
                            family=family,
                            missing_rate=(
                                missing_rate
                            ),
                            ci_level=(
                                args.ci_level
                            ),
                            n_bootstrap=(
                                args.n_bootstrap
                            ),
                            min_effects=(
                                min_effects
                            ),
                            expected_direction=(
                                args.expected_direction
                            ),
                            seed=(
                                stability_seed
                            ),
                        )
                    )

                    stability_blocks.append(
                        block
                    )

                    print(
                        f"Stabilité : "
                        f"{family}, "
                        f"n={n}, "
                        f"dz={target_dz}, "
                        f"missing="
                        f"{missing_rate}"
                    )

    stability = pd.concat(
        stability_blocks,
        ignore_index=True,
    )

    stability.to_csv(
        stability_details_path,
        index=False,
    )

    print(
        "Étape 4/4 : "
        "synthèse de stabilité"
    )

    dataset_summary = (
        summarize_stability_per_dataset(
            stability
        )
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
    print(
        "AUDIT TERMINÉ"
    )
    print("=" * 65)

    print(
        "Détails Monte Carlo : "
        f"{details_path}"
    )

    print(
        "Synthèse Monte Carlo : "
        f"{summary_path}"
    )

    print(
        "Détails stabilité : "
        f"{stability_details_path}"
    )

    print(
        "Stabilité par jeu : "
        f"{stability_dataset_path}"
    )

    print(
        "Synthèse stabilité : "
        f"{stability_summary_path}"
    )

    total_bootstrap_errors = int(
        details[
            "bootstrap_error"
        ]
        .astype(bool)
        .sum()
    )

    total_validation_errors = int(
        details[
            "validation_error"
        ]
        .notna()
        .sum()
    )

    total_defined = int(
        details[
            "estimand_defined"
        ]
        .astype(bool)
        .sum()
    )

    total_undefined = (
        len(details)
        - total_defined
    )

    print()

    print(
        f"Nombre total de lignes : "
        f"{len(details)}"
    )

    print(
        f"Estimands définis : "
        f"{total_defined}"
    )

    print(
        f"Estimands indéfinis : "
        f"{total_undefined}"
    )

    print(
        f"Erreurs bootstrap/validation : "
        f"{total_bootstrap_errors}"
    )

    print(
        f"Erreurs de validation V13.1 : "
        f"{total_validation_errors}"
    )

    if (
        total_bootstrap_errors
        > 0
        or total_validation_errors
        > 0
    ):
        print()
        print(
            "ATTENTION : des erreurs "
            "techniques ont été détectées. "
            "L'audit ne doit pas être considéré "
            "comme techniquement propre."
        )

    else:
        print()
        print(
            "Aucune erreur technique "
            "bootstrap/validation enregistrée."
        )

    print()
    print(
        "Synthèse Monte Carlo :"
    )

    print(
        summary.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
