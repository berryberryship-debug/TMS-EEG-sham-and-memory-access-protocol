# audit_monte_carlo.py
#
# Audit d'intégration de plasticity_v13_1.py.
#
# Ce script appelle directement :
#     prepare_paired_data()
#     validate_manipulation()
#
# Il ne modifie pas plasticity_v13_1.py.
#
# Les estimations ponctuelles doivent provenir de la sortie
# de validate_manipulation(). Aucune estimation indépendante
# n'est substituée silencieusement.
#
# Statuts textuels :
#
#     bootstrap_error:
#         not_applicable
#         not_reported
#         reported
#         indeterminable
#
#     point_estimate_status:
#         available
#         not_exposed
#         not_defined
#
# Modèle de données manquantes :
#
#     cell_level_mcar
#
# Sorties :
#
#     *_details.csv
#     *_summary.csv
#     *_stability_details.csv
#     *_stability_dataset_summary.csv
#     *_stability_summary.csv

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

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

PARTICIPANT_SIZES = (
    2,
    3,
    5,
    10,
    20,
    50,
)

TRUE_DZ_VALUES = (
    0.0,
    0.2,
    0.5,
    0.8,
)

MISSING_RATES = (
    0.0,
    0.10,
)

MISSINGNESS_MODEL = "cell_level_mcar"

MIN_VALID_BOOTSTRAP = 100
MIN_BOOTSTRAP_VALID_RATE = 0.80
MIN_V13_BOOTSTRAP = 1000

DEFAULT_DIRECTION = (
    "control_gt_perturbed"
)

DEFAULT_MIN_EFFECTS = {
    "raw_mean_difference": 0.3,
    "cohen_dz": 0.5,
}

BOOTSTRAP_NOT_APPLICABLE = (
    "not_applicable"
)

BOOTSTRAP_NOT_REPORTED = (
    "not_reported"
)

BOOTSTRAP_REPORTED = (
    "reported"
)

BOOTSTRAP_INDETERMINABLE = (
    "indeterminable"
)

POINT_ESTIMATE_AVAILABLE = (
    "available"
)

POINT_ESTIMATE_NOT_EXPOSED = (
    "not_exposed"
)

POINT_ESTIMATE_NOT_DEFINED = (
    "not_defined"
)


# ============================================================
# OUTILS GÉNÉRAUX
# ============================================================

def safe_float(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan

    return value if np.isfinite(value) else np.nan


def safe_mean(values) -> float:
    values = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    return (
        float(values.mean())
        if len(values)
        else np.nan
    )


def safe_median(values) -> float:
    values = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    return (
        float(values.median())
        if len(values)
        else np.nan
    )


def safe_sd(values) -> float:
    values = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    return (
        float(values.std(ddof=1))
        if len(values) > 1
        else np.nan
    )


def safe_iqr(values) -> float:
    values = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    if len(values) == 0:
        return np.nan

    return float(
        values.quantile(0.75)
        - values.quantile(0.25)
    )


def minimum_valid_bootstrap(
    n_bootstrap: int,
) -> int:
    return max(
        MIN_VALID_BOOTSTRAP,
        math.ceil(
            MIN_BOOTSTRAP_VALID_RATE
            * n_bootstrap
        ),
    )


# ============================================================
# VALIDATION DU MODULE V13.1
# ============================================================

def validate_arguments(args) -> None:
    if args.n_simulations < 1:
        raise ValueError(
            "--n-simulations doit être >= 1."
        )

    if args.n_bootstrap < MIN_V13_BOOTSTRAP:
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
            "--ci-level doit être compris "
            "entre 0 et 1."
        )

    if (
        not np.isfinite(
            args.min_effect_raw_mean_difference
        )
        or args.min_effect_raw_mean_difference <= 0
    ):
        raise ValueError(
            "Le seuil brut doit être fini "
            "et strictement positif."
        )

    if (
        not np.isfinite(
            args.min_effect_cohen_dz
        )
        or args.min_effect_cohen_dz <= 0
    ):
        raise ValueError(
            "Le seuil Cohen dz doit être fini "
            "et strictement positif."
        )

    if args.seed < 0:
        raise ValueError(
            "--seed doit être >= 0."
        )


def verify_imported_module(
    expected_path: str | None = None,
) -> str:
    """
    Vérifie la version, le nom, le chemin et les fonctions
    nécessaires de plasticity_v13_1.py.
    """

    version = getattr(
        v13,
        "__version__",
        None,
    )

    if version != EXPECTED_VERSION:
        raise RuntimeError(
            f"Version importée : {version!r}. "
            f"Version attendue : {EXPECTED_VERSION!r}."
        )

    imported_file = getattr(
        v13,
        "__file__",
        None,
    )

    if imported_file is None:
        raise RuntimeError(
            "Le chemin du module importé "
            "n'est pas disponible."
        )

    imported_path = Path(
        imported_file
    ).resolve()

    if imported_path.name != (
        "plasticity_v13_1.py"
    ):
        raise RuntimeError(
            "Le fichier importé n'est pas "
            f"plasticity_v13_1.py : {imported_path}"
        )

    if expected_path is None:
        expected = (
            Path(__file__)
            .resolve()
            .with_name(
                "plasticity_v13_1.py"
            )
        )
    else:
        expected = Path(
            expected_path
        ).resolve()

    if imported_path != expected:
        raise RuntimeError(
            "Le module importé ne correspond pas "
            "au fichier attendu.\n"
            f"Importé : {imported_path}\n"
            f"Attendu : {expected}"
        )

    required_functions = (
        "prepare_paired_data",
        "validate_manipulation",
        "_bootstrap_effect_ci",
    )

    for function_name in required_functions:
        if not hasattr(v13, function_name):
            raise RuntimeError(
                f"La fonction {function_name} "
                "est absente de V13.1."
            )

    return str(imported_path)


# ============================================================
# GÉNÉRATION DES SCÉNARIOS
# ============================================================

def generate_differences(
    n_participants: int,
    true_dz: float,
    family: str,
    seed: int,
) -> dict[str, Any]:
    """
    Génère les différences intra-sujet.

    Pour les familles non dégénérées :

        true_raw_effect = true_dz * true_sd

    Pour constant :

        la différence brute est définie ;
        Cohen dz est indéfini car la variance vraie est nulle.
    """

    if n_participants < 2:
        raise ValueError(
            "n_participants doit être >= 2."
        )

    if family not in FAMILIES:
        raise ValueError(
            f"Famille inconnue : {family}"
        )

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
            "scenario_note": (
                "Cohen dz indéfini : "
                "variance vraie nulle."
            ),
        }

    if family == "low_variance":
        true_sd = 1e-6

        scenario_note = (
            "Le seuil brut de 0,3 est exprimé "
            "dans une échelle très supérieure à "
            "l'effet brut simulé."
        )

    else:
        true_sd = 1.0
        scenario_note = (
            "Scénario standard pour l'audit."
        )

    raw_effect = (
        true_dz * true_sd
    )

    if family == "normal":
        noise = rng.normal(
            loc=0.0,
            scale=true_sd,
            size=n_participants,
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
        degrees_of_freedom = 3

        noise = (
            rng.standard_t(
                degrees_of_freedom,
                size=n_participants,
            )
            * true_sd
            / np.sqrt(3.0)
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
                "Paramètres de la famille "
                "outlier invalides."
            )

        base = rng.normal(
            loc=0.0,
            scale=np.sqrt(base_variance),
            size=n_participants,
        )

        is_outlier = (
            rng.random(n_participants)
            < probability
        )

        signs = rng.choice(
            [-1.0, 1.0],
            size=n_participants,
        )

        noise = (
            base
            + is_outlier
            * signs
            * amplitude
        )

    else:
        raise ValueError(
            f"Famille non traitée : {family}"
        )

    return {
        "differences": (
            raw_effect + noise
        ),
        "true_raw_effect": float(
            raw_effect
        ),
        "true_dz": float(true_dz),
        "true_sd": float(true_sd),
        "scenario_note": scenario_note,
    }


# ============================================================
# CONSTRUCTION ET PRÉPARATION DES DONNÉES
# ============================================================

def build_v13_dataframe(
    differences: np.ndarray,
    missing_rate: float,
    seed: int,
) -> tuple[pd.DataFrame, int]:
    """
    Construit le tableau utilisé par V13.1.

    Pour chaque participant :

        control   = D_i
        perturbed = 0

    donc :

        control - perturbed = D_i

    Les données manquantes sont introduites au niveau des
    cellules participant × condition selon cell_level_mcar.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    n = len(differences)

    if n < 2:
        raise ValueError(
            "Au moins deux participants "
            "sont nécessaires."
        )

    if not 0 <= missing_rate < 1:
        raise ValueError(
            "missing_rate doit être dans [0, 1)."
        )

    participants = np.arange(
        n,
        dtype=int,
    )

    df = pd.DataFrame({
        "participant": np.concatenate(
            [
                participants,
                participants,
            ]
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
        return df, 0

    rng = np.random.default_rng(seed)

    missing_mask = (
        rng.random(len(df))
        < missing_rate
    )

    df.loc[
        missing_mask,
        "plasticity_index",
    ] = np.nan

    return df, int(missing_mask.sum())


def extract_observed_differences(
    df: pd.DataFrame,
    min_valid_per_condition: int = 1,
) -> tuple[np.ndarray, dict]:
    """
    Exploite la sortie large de prepare_paired_data() :

        index
        plasticity_control
        plasticity_perturbed
    """

    paired, report = (
        v13.prepare_paired_data(
            df=df,
            plasticity_col="plasticity_index",
            group_col="plasticity",
            participant_col="participant",
            nan_policy="omit_trials",
            min_valid_per_condition=(
                min_valid_per_condition
            ),
        )
    )

    required_columns = {
        "plasticity_control",
        "plasticity_perturbed",
    }

    missing_columns = (
        required_columns - set(paired.columns)
    )

    if missing_columns:
        raise RuntimeError(
            "Colonnes absentes de la sortie large "
            "de prepare_paired_data() : "
            f"{sorted(missing_columns)}"
        )

    differences = (
        paired["plasticity_control"]
        - paired["plasticity_perturbed"]
    ).to_numpy(dtype=float)

    differences = differences[
        np.isfinite(differences)
    ]

    return differences, report


# ============================================================
# ESTIMANDS
# ============================================================

def true_effect_for_metric(
    scenario: dict,
    metric: str,
) -> tuple[float, bool]:
    if metric == "raw_mean_difference":
        return (
            float(
                scenario["true_raw_effect"]
            ),
            True,
        )

    if metric == "cohen_dz":
        if not np.isfinite(
            scenario["true_dz"]
        ):
            return np.nan, False

        return (
            float(scenario["true_dz"]),
            True,
        )

    raise ValueError(
        f"Métrique inconnue : {metric}"
    )


# ============================================================
# SORTIES INDISPONIBLES ET NORMALISATION V13.1
# ============================================================

def unavailable_result(
    n_bootstrap: int,
    reason: str,
    bootstrap_error: str,
    validation_error: str | None = None,
) -> dict:
    return {
        "point_estimate": np.nan,
        "point_estimate_status": (
            POINT_ESTIMATE_NOT_EXPOSED
        ),
        "ci_low": np.nan,
        "ci_high": np.nan,
        "ci_width": np.nan,
        "ci_available": False,
        "ci_unavailable_reason": reason,
        "bootstrap_error": bootstrap_error,
        "validation_error": validation_error,
        "n_bootstrap_requested": int(
            n_bootstrap
        ),
        "n_bootstrap_valid": np.nan,
        "bootstrap_valid_rate": np.nan,
        "valid": False,
    }


def get_first_value(
    result: dict,
    keys: tuple[str, ...],
    default=np.nan,
):
    for key in keys:
        if key in result:
            return result[key]

    return default


def extract_v13_point_estimate(
    result: dict,
) -> tuple[float, str]:
    """
    Recherche l'estimation ponctuelle uniquement dans la sortie
    de V13.1.

    Aucune estimation indépendante n'est calculée ici.
    """

    value = get_first_value(
        result,
        (
            "point_estimate",
            "effect_value",
            "estimate",
            "observed_effect",
            "effect_estimate",
        ),
        default=np.nan,
    )

    value = safe_float(value)

    if np.isfinite(value):
        return (
            value,
            POINT_ESTIMATE_AVAILABLE,
        )

    return (
        np.nan,
        POINT_ESTIMATE_NOT_EXPOSED,
    )


def normalize_v13_result(
    result: dict,
    n_bootstrap: int,
) -> dict:
    ci_low = safe_float(
        get_first_value(
            result,
            (
                "ci_low",
                "effect_ci_low",
            ),
        )
    )

    ci_high = safe_float(
        get_first_value(
            result,
            (
                "ci_high",
                "effect_ci_high",
            ),
        )
    )

    n_valid = safe_float(
        get_first_value(
            result,
            (
                "n_bootstrap_valid",
                "n_valid_bootstrap",
            ),
        )
    )

    valid_rate = safe_float(
        get_first_value(
            result,
            (
                "bootstrap_valid_rate",
                "valid_bootstrap_fraction",
            ),
        )
    )

    if (
        not np.isfinite(n_valid)
        and np.isfinite(valid_rate)
    ):
        n_valid = int(
            round(
                valid_rate
                * n_bootstrap
            )
        )

    if (
        not np.isfinite(valid_rate)
        and np.isfinite(n_valid)
    ):
        valid_rate = (
            n_valid / n_bootstrap
        )

    inferred_available = (
        np.isfinite(ci_low)
        and np.isfinite(ci_high)
        and np.isfinite(n_valid)
        and n_valid
        >= minimum_valid_bootstrap(
            n_bootstrap
        )
    )

    ci_available = bool(
        result.get(
            "ci_available",
            inferred_available,
        )
    )

    if ci_available:
        ci_width = (
            ci_high - ci_low
        )
    else:
        ci_low = np.nan
        ci_high = np.nan
        ci_width = np.nan

    explicit_error = result.get(
        "bootstrap_error",
        None,
    )

    if explicit_error is True:
        bootstrap_error = (
            BOOTSTRAP_REPORTED
        )

    elif explicit_error is False:
        bootstrap_error = (
            BOOTSTRAP_NOT_REPORTED
        )

    else:
        bootstrap_error = (
            BOOTSTRAP_NOT_REPORTED
        )

    point_estimate, point_status = (
        extract_v13_point_estimate(
            result
        )
    )

    return {
        "point_estimate": point_estimate,
        "point_estimate_status": (
            point_status
        ),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_width": ci_width,
        "ci_available": ci_available,
        "ci_unavailable_reason": result.get(
            "ci_unavailable_reason"
        ),
        "bootstrap_error": bootstrap_error,
        "validation_error": None,
        "n_bootstrap_requested": int(
            n_bootstrap
        ),
        "n_bootstrap_valid": n_valid,
        "bootstrap_valid_rate": valid_rate,
        "valid": bool(
            result.get(
                "valide",
                False,
            )
        ),
    }


def call_v13_validation(
    df: pd.DataFrame,
    metric: str,
    min_effect: float,
    expected_direction: str,
    ci_level: float,
    n_bootstrap: int,
    seed: int,
) -> dict:
    """
    Appelle directement validate_manipulation().

    Si l'appel lève une exception, l'étape interne responsable
    n'est pas identifiable à partir de cette exception seule.
    bootstrap_error vaut alors "indeterminable".
    """

    try:
        result = (
            v13.validate_manipulation(
                df=df,
                plasticity_col="plasticity_index",
                group_col="plasticity",
                participant_col="participant",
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
        output = unavailable_result(
            n_bootstrap=n_bootstrap,
            reason=(
                "validate_manipulation() "
                "a levé une exception."
            ),
            bootstrap_error=(
                BOOTSTRAP_INDETERMINABLE
            ),
            validation_error=(
                f"{type(exc).__name__}: {exc}"
            ),
        )

        return output

    if not isinstance(result, dict):
        return unavailable_result(
            n_bootstrap=n_bootstrap,
            reason=(
                "Sortie de validate_manipulation() "
                "inattendue."
            ),
            bootstrap_error=(
                BOOTSTRAP_INDETERMINABLE
            ),
            validation_error=(
                "La sortie n'est pas un dictionnaire."
            ),
        )

    return normalize_v13_result(
        result,
        n_bootstrap=n_bootstrap,
    )


# ============================================================
# UNE SIMULATION
# ============================================================

def run_one_simulation(
    n_participants: int,
    target_dz: float,
    family: str,
    missing_rate: float,
    ci_level: float,
    n_bootstrap: int,
    simulation_seed: int,
    min_effects: dict,
    expected_direction: str,
) -> list[dict]:
    scenario = generate_differences(
        n_participants=n_participants,
        true_dz=target_dz,
        family=family,
        seed=simulation_seed,
    )

    df, n_missing = build_v13_dataframe(
        differences=scenario["differences"],
        missing_rate=missing_rate,
        seed=simulation_seed + 1,
    )

    try:
        observed, preparation_report = (
            extract_observed_differences(
                df
            )
        )

        preparation_error = None

    except Exception as exc:
        observed = np.asarray(
            [],
            dtype=float,
        )

        preparation_report = {}

        preparation_error = (
            f"{type(exc).__name__}: {exc}"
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

        if not estimand_defined:
            result = unavailable_result(
                n_bootstrap=n_bootstrap,
                reason=(
                    "Estimand indéfini : "
                    "variance vraie nulle."
                ),
                bootstrap_error=(
                    BOOTSTRAP_NOT_APPLICABLE
                ),
            )

            result["point_estimate_status"] = (
                POINT_ESTIMATE_NOT_DEFINED
            )

            result["valid"] = np.nan

        elif preparation_error is not None:
            result = unavailable_result(
                n_bootstrap=n_bootstrap,
                reason=(
                    "Préparation des données "
                    "impossible."
                ),
                bootstrap_error=(
                    BOOTSTRAP_INDETERMINABLE
                ),
                validation_error=(
                    preparation_error
                ),
            )

        elif len(observed) < 2:
            result = unavailable_result(
                n_bootstrap=n_bootstrap,
                reason=(
                    "Moins de deux participants "
                    "appariés observés."
                ),
                bootstrap_error=(
                    BOOTSTRAP_NOT_APPLICABLE
                ),
            )

            result["n_bootstrap_valid"] = 0
            result["bootstrap_valid_rate"] = 0.0
            result["valid"] = False

        else:
            result = call_v13_validation(
                df=df,
                metric=metric,
                min_effect=min_effects[metric],
                expected_direction=(
                    expected_direction
                ),
                ci_level=ci_level,
                n_bootstrap=n_bootstrap,
                seed=validation_seed,
            )

        if not estimand_defined:
            covered = np.nan

        elif (
            result["ci_available"]
            and np.isfinite(true_effect)
            and np.isfinite(
                result["ci_low"]
            )
            and np.isfinite(
                result["ci_high"]
            )
        ):
            covered = bool(
                result["ci_low"]
                <= true_effect
                <= result["ci_high"]
            )

        else:
            covered = False

        rows.append({
            "missingness_model": (
                MISSINGNESS_MODEL
            ),
            "scenario_note": (
                scenario["scenario_note"]
            ),
            "n_participants_target": (
                n_participants
            ),
            "n_participants_observed": (
                len(observed)
            ),
            "n_missing_cells": (
                n_missing
            ),
            "missing_rate": (
                missing_rate
            ),
            "family": family,
            "target_dz": target_dz,
            "true_raw_effect": (
                scenario["true_raw_effect"]
            ),
            "true_dz": scenario["true_dz"],
            "true_sd": scenario["true_sd"],
            "effect_metric": metric,
            "min_effect": (
                min_effects[metric]
            ),
            "expected_direction": (
                expected_direction
            ),
            "true_effect": true_effect,
            "estimand_defined": (
                estimand_defined
            ),
            "point_estimate": (
                result["point_estimate"]
            ),
            "point_estimate_status": (
                result[
                    "point_estimate_status"
                ]
            ),
            "ci_low": result["ci_low"],
            "ci_high": result["ci_high"],
            "ci_width": result["ci_width"],
            "ci_available": (
                result["ci_available"]
            ),
            "ci_unavailable_reason": (
                result[
                    "ci_unavailable_reason"
                ]
            ),
            "bootstrap_error": (
                result["bootstrap_error"]
            ),
            "validation_error": (
                result["validation_error"]
            ),
            "n_bootstrap_requested": (
                result[
                    "n_bootstrap_requested"
                ]
            ),
            "n_bootstrap_valid": (
                result[
                    "n_bootstrap_valid"
                ]
            ),
            "bootstrap_valid_rate": (
                result[
                    "bootstrap_valid_rate"
                ]
            ),
            "covered": covered,
            "valid": result["valid"],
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

def summarize_details(
    details: pd.DataFrame,
) -> pd.DataFrame:
    grouping = [
        "missingness_model",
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
            missingness_model,
            family,
            n_participants,
            target_dz,
            missing_rate,
            metric,
        ) = keys

        defined = group.loc[
            group[
                "estimand_defined"
            ].astype(bool)
        ]

        undefined = group.loc[
            ~group[
                "estimand_defined"
            ].astype(bool)
        ]

        available = defined.loc[
            defined[
                "ci_available"
            ].astype(bool)
        ]

        point_available = defined.loc[
            defined[
                "point_estimate_status"
            ]
            == POINT_ESTIMATE_AVAILABLE
        ]

        n_defined = len(defined)
        n_undefined = len(undefined)
        n_available = len(available)

        n_point_available = len(
            point_available
        )

        n_point_not_exposed = int(
            (
                defined[
                    "point_estimate_status"
                ]
                == POINT_ESTIMATE_NOT_EXPOSED
            ).sum()
        )

        n_not_applicable = int(
            (
                defined[
                    "bootstrap_error"
                ]
                == BOOTSTRAP_NOT_APPLICABLE
            ).sum()
        )

        n_not_reported = int(
            (
                defined[
                    "bootstrap_error"
                ]
                == BOOTSTRAP_NOT_REPORTED
            ).sum()
        )

        n_reported = int(
            (
                defined[
                    "bootstrap_error"
                ]
                == BOOTSTRAP_REPORTED
            ).sum()
        )

        n_indeterminable = int(
            (
                defined[
                    "bootstrap_error"
                ]
                == BOOTSTRAP_INDETERMINABLE
            ).sum()
        )

        n_validation_errors = int(
            defined[
                "validation_error"
            ].notna().sum()
        )

        covered = int(
            defined[
                "covered"
            ]
            .fillna(False)
            .astype(bool)
            .sum()
        )

        estimates = point_available.dropna(
            subset=[
                "point_estimate",
                "true_effect",
            ]
        )

        if len(estimates):
            estimation_errors = (
                estimates[
                    "point_estimate"
                ]
                - estimates[
                    "true_effect"
                ]
            )

            bias = float(
                estimation_errors.mean()
            )

            rmse = float(
                np.sqrt(
                    np.mean(
                        estimation_errors**2
                    )
                )
            )

        else:
            bias = np.nan
            rmse = np.nan

        widths = available[
            "ci_width"
        ].dropna()

        mean_width = safe_mean(widths)
        sd_width = safe_sd(widths)

        rows.append({
            "missingness_model": (
                missingness_model
            ),
            "family": family,
            "n_participants": (
                n_participants
            ),
            "target_dz": target_dz,
            "missing_rate": missing_rate,
            "effect_metric": metric,
            "min_effect": safe_mean(
                group["min_effect"]
            ),
            "n_simulations_total": len(group),
            "n_estimands_defined": n_defined,
            "n_estimands_undefined": (
                n_undefined
            ),
            "estimand_undefined_rate": (
                n_undefined / len(group)
                if len(group)
                else np.nan
            ),
            "n_point_estimates_available": (
                n_point_available
            ),
            "n_point_estimates_not_exposed": (
                n_point_not_exposed
            ),
            "point_estimate_unavailable_rate": (
                n_point_not_exposed
                / n_defined
                if n_defined
                else np.nan
            ),
            "n_ci_available": n_available,
            "n_ci_unavailable": (
                n_defined - n_available
            ),
            "n_bootstrap_not_applicable": (
                n_not_applicable
            ),
            "n_bootstrap_not_reported": (
                n_not_reported
            ),
            "n_bootstrap_reported": (
                n_reported
            ),
            "n_bootstrap_indeterminable": (
                n_indeterminable
            ),
            "n_validation_errors": (
                n_validation_errors
            ),
            "ci_unavailable_rate_among_defined": (
                (n_defined - n_available)
                / n_defined
                if n_defined
                else np.nan
            ),
            "coverage_global_defined": (
                covered / n_defined
                if n_defined
                else np.nan
            ),
            "coverage_when_ci_available": (
                covered / n_available
                if n_available
                else np.nan
            ),
            "bias": bias,
            "rmse": rmse,
            "mean_ci_width": mean_width,
            "median_ci_width": safe_median(
                widths
            ),
            "iqr_ci_width": safe_iqr(
                widths
            ),
            "sd_ci_width": sd_width,
            "cv_ci_width": (
                sd_width / mean_width
                if (
                    np.isfinite(sd_width)
                    and mean_width != 0
                )
                else np.nan
            ),
            "mean_ci_low": safe_mean(
                available["ci_low"]
            ),
            "mean_ci_high": safe_mean(
                available["ci_high"]
            ),
            "mean_bootstrap_valid_rate": (
                safe_mean(
                    defined[
                        "bootstrap_valid_rate"
                    ]
                )
            ),
            "valid_rate": safe_mean(
                defined["valid"]
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# AUDIT DE STABILITÉ
# ============================================================

def run_stability_audit(
    n_datasets: int,
    n_seeds: int,
    n_participants: int,
    target_dz: float,
    family: str,
    missing_rate: float,
    ci_level: float,
    n_bootstrap: int,
    min_effects: dict,
    expected_direction: str,
    seed: int,
) -> pd.DataFrame:
    """
    Garde chaque jeu de données fixe et fait varier
    uniquement la graine bootstrap.
    """

    rows = []

    for dataset_index in range(
        n_datasets
    ):
        dataset_seed = (
            seed
            + dataset_index * 100000
        )

        scenario = generate_differences(
            n_participants=n_participants,
            true_dz=target_dz,
            family=family,
            seed=dataset_seed,
        )

        df, n_missing = build_v13_dataframe(
            differences=scenario[
                "differences"
            ],
            missing_rate=missing_rate,
            seed=dataset_seed + 1,
        )

        try:
            observed, _ = (
                extract_observed_differences(
                    df
                )
            )

            preparation_error = None

        except Exception as exc:
            observed = np.asarray(
                [],
                dtype=float,
            )

            preparation_error = (
                f"{type(exc).__name__}: {exc}"
            )

        for metric_index, metric in enumerate(
            METRICS
        ):
            _, estimand_defined = (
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
                    + metric_index * 100000
                    + seed_index
                )

                if not estimand_defined:
                    result = unavailable_result(
                        n_bootstrap=n_bootstrap,
                        reason=(
                            "Estimand indéfini."
                        ),
                        bootstrap_error=(
                            BOOTSTRAP_NOT_APPLICABLE
                        ),
                    )

                    result[
                        "point_estimate_status"
                    ] = (
                        POINT_ESTIMATE_NOT_DEFINED
                    )

                    result["valid"] = np.nan

                elif preparation_error is not None:
                    result = unavailable_result(
                        n_bootstrap=n_bootstrap,
                        reason=(
                            "Préparation impossible."
                        ),
                        bootstrap_error=(
                            BOOTSTRAP_INDETERMINABLE
                        ),
                        validation_error=(
                            preparation_error
                        ),
                    )

                elif len(observed) < 2:
                    result = unavailable_result(
                        n_bootstrap=n_bootstrap,
                        reason=(
                            "Moins de deux participants "
                            "appariés observés."
                        ),
                        bootstrap_error=(
                            BOOTSTRAP_NOT_APPLICABLE
                        ),
                    )

                    result["n_bootstrap_valid"] = 0
                    result["bootstrap_valid_rate"] = 0.0
                    result["valid"] = False

                else:
                    result = call_v13_validation(
                        df=df,
                        metric=metric,
                        min_effect=min_effects[
                            metric
                        ],
                        expected_direction=(
                            expected_direction
                        ),
                        ci_level=ci_level,
                        n_bootstrap=n_bootstrap,
                        seed=bootstrap_seed,
                    )

                rows.append({
                    "missingness_model": (
                        MISSINGNESS_MODEL
                    ),
                    "family": family,
                    "n_participants": (
                        n_participants
                    ),
                    "target_dz": target_dz,
                    "true_dz": scenario["true_dz"],
                    "true_raw_effect": (
                        scenario[
                            "true_raw_effect"
                        ]
                    ),
                    "missing_rate": missing_rate,
                    "n_missing_cells": n_missing,
                    "dataset_index": (
                        dataset_index
                    ),
                    "dataset_seed": dataset_seed,
                    "seed_index": seed_index,
                    "effect_metric": metric,
                    "min_effect": (
                        min_effects[metric]
                    ),
                    "estimand_defined": (
                        estimand_defined
                    ),
                    "point_estimate": (
                        result["point_estimate"]
                    ),
                    "point_estimate_status": (
                        result[
                            "point_estimate_status"
                        ]
                    ),
                    "ci_low": result["ci_low"],
                    "ci_high": result["ci_high"],
                    "ci_width": result["ci_width"],
                    "ci_available": (
                        result["ci_available"]
                    ),
                    "ci_unavailable_reason": (
                        result[
                            "ci_unavailable_reason"
                        ]
                    ),
                    "bootstrap_error": (
                        result["bootstrap_error"]
                    ),
                    "validation_error": (
                        result["validation_error"]
                    ),
                    "n_bootstrap_valid": (
                        result[
                            "n_bootstrap_valid"
                        ]
                    ),
                    "bootstrap_valid_rate": (
                        result[
                            "bootstrap_valid_rate"
                        ]
                    ),
                    "valid": result["valid"],
                    "bootstrap_seed": (
                        bootstrap_seed
                    ),
                })

    return pd.DataFrame(rows)


def summarize_stability_per_dataset(
    stability: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calcule la dispersion des bornes et l'accord des statuts
    entre graines, séparément pour chaque jeu de données.
    """

    grouping = [
        "missingness_model",
        "family",
        "n_participants",
        "target_dz",
        "true_dz",
        "true_raw_effect",
        "missing_rate",
        "dataset_index",
        "dataset_seed",
        "effect_metric",
        "min_effect",
    ]

    rows = []

    for keys, group in stability.groupby(
        grouping,
        dropna=False,
    ):
        (
            missingness_model,
            family,
            n_participants,
            target_dz,
            true_dz,
            true_raw_effect,
            missing_rate,
            dataset_index,
            dataset_seed,
            metric,
            min_effect,
        ) = keys

        estimand_defined = bool(
            group[
                "estimand_defined"
            ].iloc[0]
        )

        if not estimand_defined:
            rows.append({
                "missingness_model": (
                    missingness_model
                ),
                "family": family,
                "n_participants": (
                    n_participants
                ),
                "target_dz": target_dz,
                "true_dz": true_dz,
                "true_raw_effect": (
                    true_raw_effect
                ),
                "missing_rate": missing_rate,
                "dataset_index": dataset_index,
                "dataset_seed": dataset_seed,
                "effect_metric": metric,
                "min_effect": min_effect,
                "estimand_defined": False,
                "n_seeds": len(group),
                "n_point_estimates_available": 0,
                "n_point_estimates_not_exposed": 0,
                "n_ci_available": 0,
                "n_bootstrap_not_applicable": (
                    len(group)
                ),
                "n_bootstrap_not_reported": 0,
                "n_bootstrap_reported": 0,
                "n_bootstrap_indeterminable": 0,
                "n_validation_errors": 0,
                "ci_available_rate": np.nan,
                "ci_low_sd": np.nan,
                "ci_high_sd": np.nan,
                "mean_ci_width": np.nan,
                "sd_ci_width": np.nan,
                "cv_ci_width": np.nan,
                "valid_rate": np.nan,
                "valid_status_agreement": np.nan,
            })

            continue

        available = group.loc[
            group[
                "ci_available"
            ].astype(bool)
        ]

        n_seeds = len(group)
        n_available = len(available)

        n_point_available = int(
            (
                group[
                    "point_estimate_status"
                ]
                == POINT_ESTIMATE_AVAILABLE
            ).sum()
        )

        n_point_not_exposed = int(
            (
                group[
                    "point_estimate_status"
                ]
                == POINT_ESTIMATE_NOT_EXPOSED
            ).sum()
        )

        n_not_applicable = int(
            (
                group[
                    "bootstrap_error"
                ]
                == BOOTSTRAP_NOT_APPLICABLE
            ).sum()
        )

        n_not_reported = int(
            (
                group[
                    "bootstrap_error"
                ]
                == BOOTSTRAP_NOT_REPORTED
            ).sum()
        )

        n_reported = int(
            (
                group[
                    "bootstrap_error"
                ]
                == BOOTSTRAP_REPORTED
            ).sum()
        )

        n_indeterminable = int(
            (
                group[
                    "bootstrap_error"
                ]
                == BOOTSTRAP_INDETERMINABLE
            ).sum()
        )

        n_validation_errors = int(
            group[
                "validation_error"
            ].notna().sum()
        )

        widths = available[
            "ci_width"
        ]

        mean_width = safe_mean(widths)
        sd_width = safe_sd(widths)

        valid_values = (
            group["valid"]
            .dropna()
            .astype(bool)
        )

        if len(valid_values):
            valid_rate = float(
                valid_values.mean()
            )

            status_agreement = max(
                valid_rate,
                1.0 - valid_rate,
            )

        else:
            valid_rate = np.nan
            status_agreement = np.nan

        rows.append({
            "missingness_model": (
                missingness_model
            ),
            "family": family,
            "n_participants": (
                n_participants
            ),
            "target_dz": target_dz,
            "true_dz": true_dz,
            "true_raw_effect": (
                true_raw_effect
            ),
            "missing_rate": missing_rate,
            "dataset_index": dataset_index,
            "dataset_seed": dataset_seed,
            "effect_metric": metric,
            "min_effect": min_effect,
            "estimand_defined": True,
            "n_seeds": n_seeds,
            "n_point_estimates_available": (
                n_point_available
            ),
            "n_point_estimates_not_exposed": (
                n_point_not_exposed
            ),
            "n_ci_available": n_available,
            "n_bootstrap_not_applicable": (
                n_not_applicable
            ),
            "n_bootstrap_not_reported": (
                n_not_reported
            ),
            "n_bootstrap_reported": (
                n_reported
            ),
            "n_bootstrap_indeterminable": (
                n_indeterminable
            ),
            "n_validation_errors": (
                n_validation_errors
            ),
            "ci_available_rate": (
                n_available / n_seeds
                if n_seeds
                else np.nan
            ),
            "ci_low_sd": safe_sd(
                available["ci_low"]
            ),
            "ci_high_sd": safe_sd(
                available["ci_high"]
            ),
            "mean_ci_width": mean_width,
            "sd_ci_width": sd_width,
            "cv_ci_width": (
                sd_width / mean_width
                if (
                    np.isfinite(sd_width)
                    and mean_width != 0
                )
                else np.nan
            ),
            "valid_rate": valid_rate,
            "valid_status_agreement": (
                status_agreement
            ),
        })

    return pd.DataFrame(rows)


def summarize_stability_between_datasets(
    dataset_summary: pd.DataFrame,
) -> pd.DataFrame:
    """
    Résume entre jeux les statistiques déjà calculées
    à l'intérieur de chaque jeu fixe.
    """

    grouping = [
        "missingness_model",
        "family",
        "n_participants",
        "target_dz",
        "true_dz",
        "true_raw_effect",
        "missing_rate",
        "effect_metric",
        "min_effect",
    ]

    rows = []

    for keys, group in dataset_summary.groupby(
        grouping,
        dropna=False,
    ):
        (
            missingness_model,
            family,
            n_participants,
            target_dz,
            true_dz,
            true_raw_effect,
            missing_rate,
            metric,
            min_effect,
        ) = keys

        defined = group.loc[
            group[
                "estimand_defined"
            ].astype(bool)
        ]

        rows.append({
            "missingness_model": (
                missingness_model
            ),
            "family": family,
            "n_participants": (
                n_participants
            ),
            "target_dz": target_dz,
            "true_dz": true_dz,
            "true_raw_effect": (
                true_raw_effect
            ),
            "missing_rate": missing_rate,
            "effect_metric": metric,
            "min_effect": min_effect,
            "n_datasets_total": len(group),
            "n_datasets_defined": len(
                defined
            ),
            "estimand_undefined_rate": (
                1.0
                - len(defined) / len(group)
                if len(group)
                else np.nan
            ),
            "mean_ci_available_rate": safe_mean(
                defined[
                    "ci_available_rate"
                ]
            ),
            "sd_ci_available_rate": safe_sd(
                defined[
                    "ci_available_rate"
                ]
            ),
            "mean_point_estimate_available_rate": safe_mean(
                defined[
                    "n_point_estimates_available"
                ]
                / defined["n_seeds"]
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
            "mean_dataset_ci_width": safe_mean(
                defined["mean_ci_width"]
            ),
            "median_dataset_ci_width": safe_median(
                defined["mean_ci_width"]
            ),
            "iqr_dataset_ci_width": safe_iqr(
                defined["mean_ci_width"]
            ),
            "mean_dataset_width_sd": safe_mean(
                defined["sd_ci_width"]
            ),
            "median_dataset_width_sd": safe_median(
                defined["sd_ci_width"]
            ),
            "mean_dataset_width_cv": safe_mean(
                defined["cv_ci_width"]
            ),
            "median_dataset_width_cv": safe_median(
                defined["cv_ci_width"]
            ),
            "mean_valid_rate": safe_mean(
                defined["valid_rate"]
            ),
            "sd_valid_rate": safe_sd(
                defined["valid_rate"]
            ),
            "mean_valid_status_agreement": safe_mean(
                defined[
                    "valid_status_agreement"
                ]
            ),
            "iqr_valid_status_agreement": safe_iqr(
                defined[
                    "valid_status_agreement"
                ]
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit Monte Carlo de V13.1 "
            "avec estimations exposées par V13.1."
        )
    )

    parser.add_argument(
        "--module-path",
        type=str,
        default=None,
        help=(
            "Chemin attendu vers "
            "plasticity_v13_1.py."
        ),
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
        default=DEFAULT_DIRECTION,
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
        "cohen_dz": (
            args.min_effect_cohen_dz
        ),
    }

    imported_path = verify_imported_module(
        args.module_path
    )

    print(
        f"Module utilisé : {imported_path}"
    )

    print(
        f"Version utilisée : {v13.__version__}"
    )

    print(
        f"Modèle de données manquantes : "
        f"{MISSINGNESS_MODEL}"
    )

    print(
        f"Seuil différence brute : "
        f"{min_effects['raw_mean_difference']}"
    )

    print(
        f"Seuil Cohen dz : "
        f"{min_effects['cohen_dz']}"
    )

    print(
        f"Direction : {args.expected_direction}"
    )

    prefix = Path(
        args.output_prefix
    )

    prefix.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    details_path = prefix.with_name(
        prefix.name + "_details.csv"
    )

    summary_path = prefix.with_name(
        prefix.name + "_summary.csv"
    )

    stability_details_path = prefix.with_name(
        prefix.name
        + "_stability_details.csv"
    )

    stability_dataset_path = prefix.with_name(
        prefix.name
        + "_stability_dataset_summary.csv"
    )

    stability_summary_path = prefix.with_name(
        prefix.name
        + "_stability_summary.csv"
    )

    print()
    print(
        "Étape 1 : audit Monte Carlo"
    )

    all_rows = []
    scenario_index = 0

    total_scenarios = (
        len(FAMILIES)
        * len(PARTICIPANT_SIZES)
        * len(TRUE_DZ_VALUES)
        * len(MISSING_RATES)
    )

    for family in FAMILIES:
        for n_participants in PARTICIPANT_SIZES:
            for target_dz in TRUE_DZ_VALUES:
                for missing_rate in MISSING_RATES:
                    print(
                        f"Scénario "
                        f"{scenario_index + 1}/"
                        f"{total_scenarios} : "
                        f"{family}, "
                        f"n={n_participants}, "
                        f"dz={target_dz}, "
                        f"missing={missing_rate}"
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

                        all_rows.extend(
                            run_one_simulation(
                                n_participants=(
                                    n_participants
                                ),
                                target_dz=target_dz,
                                family=family,
                                missing_rate=(
                                    missing_rate
                                ),
                                ci_level=args.ci_level,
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

                    scenario_index += 1

    details = pd.DataFrame(
        all_rows
    )

    details.to_csv(
        details_path,
        index=False,
    )

    summary = summarize_details(
        details
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print(
        "Étape 2 : audit de stabilité"
    )

    stability_blocks = []

    for family in FAMILIES:
        for n_participants in PARTICIPANT_SIZES:
            for target_dz in TRUE_DZ_VALUES:
                for missing_rate in MISSING_RATES:
                    stability_seed = (
                        args.seed
                        + n_participants * 1000
                        + int(target_dz * 1000)
                        + int(missing_rate * 10000)
                    )

                    stability_blocks.append(
                        run_stability_audit(
                            n_datasets=(
                                args.stability_datasets
                            ),
                            n_seeds=(
                                args.stability_seeds
                            ),
                            n_participants=(
                                n_participants
                            ),
                            target_dz=target_dz,
                            family=family,
                            missing_rate=(
                                missing_rate
                            ),
                            ci_level=args.ci_level,
                            n_bootstrap=(
                                args.n_bootstrap
                            ),
                            min_effects=(
                                min_effects
                            ),
                            expected_direction=(
                                args.expected_direction
                            ),
                            seed=stability_seed,
                        )
                    )

    stability_details = pd.concat(
        stability_blocks,
        ignore_index=True,
    )

    stability_details.to_csv(
        stability_details_path,
        index=False,
    )

    stability_dataset_summary = (
        summarize_stability_per_dataset(
            stability_details
        )
    )

    stability_dataset_summary.to_csv(
        stability_dataset_path,
        index=False,
    )

    stability_summary = (
        summarize_stability_between_datasets(
            stability_dataset_summary
        )
    )

    stability_summary.to_csv(
        stability_summary_path,
        index=False,
    )

    total_not_exposed = int(
        (
            details[
                "point_estimate_status"
            ]
            == POINT_ESTIMATE_NOT_EXPOSED
        ).sum()
    )

    total_indeterminable = int(
        (
            details[
                "bootstrap_error"
            ]
            == BOOTSTRAP_INDETERMINABLE
        ).sum()
    )

    total_validation_errors = int(
        details[
            "validation_error"
        ]
        .notna()
        .sum()
    )

    print()
    print("=" * 70)
    print("AUDIT TERMINÉ")
    print("=" * 70)
    print(
        f"Détails : {details_path}"
    )
    print(
        f"Synthèse : {summary_path}"
    )
    print(
        f"Stabilité détaillée : "
        f"{stability_details_path}"
    )
    print(
        f"Stabilité par jeu : "
        f"{stability_dataset_path}"
    )
    print(
        f"Stabilité entre jeux : "
        f"{stability_summary_path}"
    )
    print()
    print(
        "Estimations ponctuelles non exposées "
        f"par V13.1 : {total_not_exposed}"
    )
    print(
        "Erreurs bootstrap indéterminables : "
        f"{total_indeterminable}"
    )
    print(
        "Erreurs de validation : "
        f"{total_validation_errors}"
    )

    if total_not_exposed:
        print()
        print(
            "ATTENTION : bias et RMSE sont partiellement "
            "ou totalement indisponibles lorsque V13.1 "
            "n'expose pas l'estimation ponctuelle."
        )

    if total_indeterminable:
        print()
        print(
            "ATTENTION : certaines exceptions ne "
            "permettent pas d'identifier l'étape "
            "interne responsable."
        )


if __name__ == "__main__":
    main()
