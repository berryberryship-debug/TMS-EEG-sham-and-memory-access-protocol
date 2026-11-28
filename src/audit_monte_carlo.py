# audit_monte_carlo.py
#
# Audit Monte Carlo de la validation statistique V13.1.
#
# Deux métriques d'effet appariées :
#   - différence moyenne brute ;
#   - Cohen dz.
#
# Le bootstrap est percentile et rééchantillonne les participants,
# c'est-à-dire les différences intra-sujet.
#
# Scénarios :
#   familles = normal, skewed, heavy_tail, outlier,
#               low_variance, constant
#   n = 2, 3, 5, 10, 20, 50
#   target_dz = 0, 0.2, 0.5, 0.8
#   missingness = 0 %, 10 % MCAR cellule
#
# Seuils préspécifiés :
#   raw_mean_difference : 0.3
#   cohen_dz             : 0.5
#   direction            : control_gt_perturbed
#
# IMPORTANT :
# Ce script est un AUDIT de comportement statistique de V13.1.
# Il ne constitue pas à lui seul une preuve que V13.1 est correcte.
#
# Sorties :
#   <prefix>_details.csv
#   <prefix>_summary.csv
#   <prefix>_stability_details.csv
#   <prefix>_stability_dataset_summary.csv
#   <prefix>_stability_summary.csv
#
# Exemple :
#   python audit_monte_carlo.py
#
# Pour un essai rapide :
#   python audit_monte_carlo.py \
#       --n-simulations 10 \
#       --n-bootstrap 1000 \
#       --stability-datasets 1 \
#       --stability-seeds 10 \
#       --output-prefix audit_smoke
#
# ----------------------------------------------------------------------

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import plasticity_v13_1 as v13


# ======================================================================
# CONFIGURATION
# ======================================================================

EXPECTED_V13_VERSION = "13.1"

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

N_VALUES = (
    2,
    3,
    5,
    10,
    20,
    50,
)

TARGET_DZ_VALUES = (
    0.0,
    0.2,
    0.5,
    0.8,
)

MISSING_RATES = (
    0.0,
    0.10,
)

MIN_BOOTSTRAP_VALID_RATE = 0.80
MIN_BOOTSTRAP_VALID_ABSOLUTE = 100

MIN_EFFECT_RAW_MEAN_DIFFERENCE = 0.3
MIN_EFFECT_COHEN_DZ = 0.5

EXPECTED_DIRECTION = "control_gt_perturbed"

DEFAULT_N_SIMULATIONS = 5000
DEFAULT_N_BOOTSTRAP = 5000

DEFAULT_STABILITY_DATASETS = 5
DEFAULT_STABILITY_SEEDS = 100

DEFAULT_SEED = 20261128

GROUP_CONTROL = "plasticity_control"
GROUP_PERTURBED = "plasticity_perturbed"


# ======================================================================
# UTILITAIRES
# ======================================================================

def _as_float(value: Any) -> Optional[float]:
    """Convertit proprement une valeur en float ou retourne None."""
    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(result):
        return None

    return result


def _as_bool(value: Any) -> Optional[bool]:
    """Convertit proprement une valeur booléenne ou retourne None."""
    if value is None:
        return None

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {
            "true",
            "1",
            "yes",
            "oui",
            "available",
            "disponible",
        }:
            return True

        if normalized in {
            "false",
            "0",
            "no",
            "non",
            "unavailable",
            "indisponible",
        }:
            return False

    return None


def _safe_mean(values: Iterable[float]) -> float:
    """Moyenne NaN-safe."""
    values = list(values)

    if not values:
        return float("nan")

    array = np.asarray(values, dtype=float)

    if array.size == 0:
        return float("nan")

    return float(np.nanmean(array))


def _safe_std(values: Iterable[float], ddof: int = 1) -> float:
    """Écart-type NaN-safe."""
    values = list(values)

    if not values:
        return float("nan")

    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]

    if finite.size <= ddof:
        return float("nan")

    return float(np.std(finite, ddof=ddof))


def _percentile(values: Iterable[float], q: float) -> float:
    """Percentile NaN-safe."""
    values = list(values)

    if not values:
        return float("nan")

    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]

    if finite.size == 0:
        return float("nan")

    return float(np.percentile(finite, q))


def _cohen_dz(differences: np.ndarray) -> float:
    """
    Calcule Cohen dz sur les différences appariées.

    dz = moyenne(D) / SD(D)

    avec SD échantillonnal, ddof=1.
    """
    differences = np.asarray(differences, dtype=float)

    if differences.ndim != 1:
        raise ValueError("differences doit être un vecteur 1-D.")

    differences = differences[np.isfinite(differences)]

    if differences.size < 2:
        return float("nan")

    sd = float(np.std(differences, ddof=1))

    if not np.isfinite(sd) or sd == 0.0:
        return float("nan")

    return float(np.mean(differences) / sd)


def _raw_mean_difference(differences: np.ndarray) -> float:
    """Calcule la différence moyenne brute."""
    differences = np.asarray(differences, dtype=float)

    finite = differences[np.isfinite(differences)]

    if finite.size == 0:
        return float("nan")

    return float(np.mean(finite))


# ======================================================================
# SEUILS
# ======================================================================

def threshold_for_metric(metric: str) -> float:
    """Retourne le seuil préspécifié correspondant à la métrique."""
    if metric == "raw_mean_difference":
        return MIN_EFFECT_RAW_MEAN_DIFFERENCE

    if metric == "cohen_dz":
        return MIN_EFFECT_COHEN_DZ

    raise ValueError(f"Métrique inconnue : {metric}")


# ======================================================================
# VALIDATION DE L'ENVIRONNEMENT V13.1
# ======================================================================

def verify_v13_environment() -> Dict[str, Any]:
    """
    Vérifie que le module importé est bien V13.1 et que les fonctions
    nécessaires sont présentes.
    """
    module_path = os.path.abspath(getattr(v13, "__file__", ""))

    version = getattr(v13, "__version__", None)

    required_functions = (
        "prepare_paired_data",
        "validate_manipulation",
    )

    missing_functions = [
        name
        for name in required_functions
        if not callable(getattr(v13, name, None))
    ]

    version_ok = version == EXPECTED_V13_VERSION

    path_ok = bool(module_path)

    result = {
        "module_path": module_path,
        "version": version,
        "expected_version": EXPECTED_V13_VERSION,
        "version_ok": version_ok,
        "path_ok": path_ok,
        "missing_functions": missing_functions,
        "environment_ok": (
            path_ok
            and version_ok
            and len(missing_functions) == 0
        ),
    }

    return result


# ======================================================================
# GÉNÉRATION DES DIFFÉRENCES VRAIES
# ======================================================================

def generate_differences(
    rng: np.random.Generator,
    n: int,
    family: str,
    target_dz: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Génère les différences vraies :

        D_i = Y_control - Y_perturbed

    Pour les familles non constantes :

        true_mean = target_dz * true_sd

    avec true_sd = 1 pour toutes les familles sauf low_variance.

    Pour les distributions symétriques ou centrées, le déplacement de
    la moyenne est ajouté directement aux différences.
    """

    if n < 2:
        raise ValueError("n doit être >= 2.")

    if family not in FAMILIES:
        raise ValueError(f"Famille inconnue : {family}")

    if family == "constant":
        raw_effect = float(target_dz)

        differences = np.full(
            n,
            raw_effect,
            dtype=float,
        )

        metadata = {
            "true_raw_effect": raw_effect,
            "true_dz": None,
            "true_sd": 0.0,
            "distribution": "constant",
            "outlier_probability": 0.0,
            "outlier_amplitude": 0.0,
        }

        return differences, metadata

    if family == "low_variance":
        true_sd = 1e-6
    else:
        true_sd = 1.0

    true_raw_effect = float(target_dz * true_sd)

    # --------------------------------------------------------------
    # NORMAL
    # --------------------------------------------------------------
    if family == "normal":
        noise = rng.normal(
            loc=0.0,
            scale=true_sd,
            size=n,
        )

    # --------------------------------------------------------------
    # SKEWED
    # --------------------------------------------------------------
    elif family == "skewed":
        # Exponentielle centrée :
        #
        # X ~ Exp(1)
        # E[X] = 1
        # SD[X] = 1
        #
        # X - 1 est donc centrée avec SD = 1.
        noise = rng.exponential(
            scale=true_sd,
            size=n,
        ) - true_sd

    # --------------------------------------------------------------
    # HEAVY TAIL
    # --------------------------------------------------------------
    elif family == "heavy_tail":
        # Student-t avec 3 degrés de liberté.
        #
        # Pour df=3, la variance existe mais les queues sont lourdes.
        # Var(t_3) = 3 / (3 - 2) = 3.
        #
        # Division par sqrt(3) permet de ramener la variance théorique
        # à 1.
        raw = rng.standard_t(
            df=3,
            size=n,
        )

        noise = raw / math.sqrt(3.0)
        noise *= true_sd

    # --------------------------------------------------------------
    # OUTLIER
    # --------------------------------------------------------------
    elif family == "outlier":
        p_outlier = 0.02
        amplitude = 5.0 * true_sd

        # Pour conserver une variance théorique totale proche de
        # true_sd² :
        #
        # base_variance + p * amplitude² = true_sd²
        #
        # donc :
        #
        # base_variance = true_sd² - p * amplitude²
        #
        base_variance = (
            true_sd ** 2
            - p_outlier * amplitude ** 2
        )

        if base_variance <= 0:
            raise ValueError(
                "La variance de base devient non positive "
                "dans la famille outlier."
            )

        noise = rng.normal(
            loc=0.0,
            scale=math.sqrt(base_variance),
            size=n,
        )

        is_outlier = rng.random(n) < p_outlier

        signs = rng.choice(
            np.array([-1.0, 1.0]),
            size=n,
        )

        noise[is_outlier] += (
            signs[is_outlier] * amplitude
        )

    else:
        raise AssertionError(
            f"Famille non traitée : {family}"
        )

    differences = (
        true_raw_effect
        + noise
    )

    metadata = {
        "true_raw_effect": true_raw_effect,
        "true_dz": float(target_dz),
        "true_sd": true_sd,
        "distribution": family,
        "outlier_probability": (
            0.02 if family == "outlier" else 0.0
        ),
        "outlier_amplitude": (
            5.0 * true_sd if family == "outlier" else 0.0
        ),
    }

    return differences.astype(float), metadata


# ======================================================================
# CONSTRUCTION DU DATAFRAME V13.1
# ======================================================================

def build_paired_dataframe(
    differences: np.ndarray,
    missing_rate: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Construit un dataframe long avec les deux conditions.

    Chaque participant possède :

        plasticity_control    = D_i
        plasticity_perturbed  = 0

    de sorte que :

        control - perturbed = D_i

    Le missingness est ensuite appliqué cellule par cellule,
    indépendamment, selon un mécanisme MCAR.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    n = differences.size

    df = pd.DataFrame(
        {
            "participant_id": np.arange(
                1,
                n + 1,
                dtype=int,
            ),
            "condition": np.repeat(
                [
                    GROUP_CONTROL,
                    GROUP_PERTURBED,
                ],
                n,
            ),
            "outcome": np.concatenate(
                [
                    differences,
                    np.zeros(n, dtype=float),
                ]
            ),
        }
    )

    if missing_rate > 0.0:
        missing_mask = (
            rng.random(len(df))
            < missing_rate
        )

        df.loc[
            missing_mask,
            "outcome",
        ] = np.nan

    return df


# ======================================================================
# EXTRACTION DES DIFFÉRENCES OBSERVÉES
# ======================================================================

def extract_observed_differences(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Passe par prepare_paired_data() de V13.1 afin que l'audit utilise
    réellement la même préparation de données que la validation.

    La fonction retourne les différences complètes observables
    et les métadonnées de préparation.
    """

    prepared, report = v13.prepare_paired_data(
        df,
        group_col="condition",
        outcome_col="outcome",
        subject_col="participant_id",
    )

    if not isinstance(prepared, pd.DataFrame):
        raise TypeError(
            "prepare_paired_data() n'a pas retourné un DataFrame."
        )

    required_columns = {
        GROUP_CONTROL,
        GROUP_PERTURBED,
    }

    missing_columns = (
        required_columns
        - set(prepared.columns)
    )

    if missing_columns:
        raise ValueError(
            "Colonnes attendues absentes après "
            f"prepare_paired_data() : {sorted(missing_columns)}"
        )

    complete = prepared[
        [
            GROUP_CONTROL,
            GROUP_PERTURBED,
        ]
    ].dropna()

    if complete.empty:
        differences = np.array([], dtype=float)
    else:
        differences = (
            complete[GROUP_CONTROL].to_numpy(dtype=float)
            - complete[GROUP_PERTURBED].to_numpy(dtype=float)
        )

    metadata = {
        "n_prepared": int(len(prepared)),
        "n_complete": int(len(complete)),
        "prepare_report": report,
    }

    return differences, metadata


# ======================================================================
# VRAIS PARAMÈTRES
# ======================================================================

def true_effect_for_metric(
    metric: str,
    generation_metadata: Dict[str, Any],
) -> Optional[float]:
    """Retourne le paramètre vrai correspondant à la métrique."""

    if metric == "raw_mean_difference":
        return _as_float(
            generation_metadata["true_raw_effect"]
        )

    if metric == "cohen_dz":
        return _as_float(
            generation_metadata["true_dz"]
        )

    raise ValueError(
        f"Métrique inconnue : {metric}"
    )


# ======================================================================
# NORMALISATION DE LA SORTIE V13.1
# ======================================================================

def normalize_v13_result(
    result: Any,
) -> Dict[str, Any]:
    """
    Normalise la sortie de validate_manipulation() sans supposer
    qu'un seul nom de clé est utilisé.

    IMPORTANT :
    aucune estimation n'est reconstruite ici à partir des données.
    Les estimations doivent provenir de la sortie V13.1 elle-même.
    """

    if not isinstance(result, dict):
        return {
            "raw_result_type": type(result).__name__,
            "point_estimate": None,
            "ci_low": None,
            "ci_high": None,
            "bootstrap_valid": None,
            "bootstrap_valid_rate": None,
            "bootstrap_requested": None,
            "bootstrap_error": None,
            "validation_valid": None,
            "reason": "result_not_dict",
            "available": False,
        }

    point_keys = (
        "point_estimate",
        "effect_value",
        "estimate",
        "observed_effect",
        "effect_estimate",
    )

    ci_low_keys = (
        "ci_low",
        "lower",
        "ci_lower",
        "confidence_interval_low",
    )

    ci_high_keys = (
        "ci_high",
        "upper",
        "ci_upper",
        "confidence_interval_high",
    )

    valid_keys = (
        "bootstrap_valid",
        "n_bootstrap_valid",
        "valid_bootstrap",
    )

    rate_keys = (
        "bootstrap_valid_rate",
        "valid_rate",
        "bootstrap_rate",
    )

    requested_keys = (
        "bootstrap_requested",
        "n_bootstrap",
        "requested_bootstrap",
    )

    validation_keys = (
        "valide",
        "valid",
        "validation_valid",
    )

    reason_keys = (
        "reason",
        "validation_reason",
        "message",
    )

    error_keys = (
        "bootstrap_error",
        "bootstrap_failed",
    )

    def first_value(keys: Tuple[str, ...]) -> Any:
        for key in keys:
            if key in result:
                return result[key]
        return None

    point = _as_float(
        first_value(point_keys)
    )

    ci_low = _as_float(
        first_value(ci_low_keys)
    )

    ci_high = _as_float(
        first_value(ci_high_keys)
    )

    bootstrap_valid_raw = first_value(valid_keys)

    if bootstrap_valid_raw is not None:
        try:
            bootstrap_valid = int(
                bootstrap_valid_raw
            )
        except (TypeError, ValueError):
            bootstrap_valid = None
    else:
        bootstrap_valid = None

    bootstrap_requested_raw = first_value(
        requested_keys
    )

    if bootstrap_requested_raw is not None:
        try:
            bootstrap_requested = int(
                bootstrap_requested_raw
            )
        except (TypeError, ValueError):
            bootstrap_requested = None
    else:
        bootstrap_requested = None

    bootstrap_valid_rate = _as_float(
        first_value(rate_keys)
    )

    if (
        bootstrap_valid_rate is None
        and bootstrap_valid is not None
        and bootstrap_requested not in (
            None,
            0,
        )
    ):
        bootstrap_valid_rate = (
            bootstrap_valid
            / bootstrap_requested
        )

    bootstrap_error = _as_bool(
        first_value(error_keys)
    )

    validation_valid = _as_bool(
        first_value(validation_keys)
    )

    reason = first_value(
        reason_keys
    )

    ci_available = (
        ci_low is not None
        and ci_high is not None
    )

    if bootstrap_valid_rate is not None:
        bootstrap_available = (
            bootstrap_valid_rate
            >= MIN_BOOTSTRAP_VALID_RATE
        )
    elif bootstrap_valid is not None:
        if bootstrap_requested is not None:
            bootstrap_available = (
                bootstrap_valid
                >= max(
                    MIN_BOOTSTRAP_VALID_ABSOLUTE,
                    math.ceil(
                        MIN_BOOTSTRAP_VALID_RATE
                        * bootstrap_requested
                    ),
                )
            )
        else:
            bootstrap_available = None
    else:
        bootstrap_available = None

    if bootstrap_error is None:
        bootstrap_error_status = (
            "not_reported"
        )
    elif bootstrap_error:
        bootstrap_error_status = (
            "reported_error"
        )
    else:
        bootstrap_error_status = (
            "reported_no_error"
        )

    return {
        "raw_result_type": type(result).__name__,
        "point_estimate": point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_available": ci_available,
        "bootstrap_valid": bootstrap_valid,
        "bootstrap_valid_rate": bootstrap_valid_rate,
        "bootstrap_requested": bootstrap_requested,
        "bootstrap_available": bootstrap_available,
        "bootstrap_error": bootstrap_error,
        "bootstrap_error_status": (
            bootstrap_error_status
        ),
        "validation_valid": validation_valid,
        "reason": reason,
        "available": (
            point is not None
            or ci_available
            or validation_valid is not None
        ),
        "raw_result": result,
    }


# ======================================================================
# APPEL À V13.1
# ======================================================================

def call_v13_validation(
    df: pd.DataFrame,
    metric: str,
    bootstrap_seed: int,
    n_bootstrap: int,
) -> Dict[str, Any]:
    """
    Appelle directement validate_manipulation().

    Toute exception est enregistrée comme erreur d'audit,
    sans la transformer silencieusement en résultat statistique.
    """

    threshold = threshold_for_metric(
        metric
    )

    try:
        result = v13.validate_manipulation(
            df,
            effect_metric=metric,
            min_effect=threshold,
            expected_direction=EXPECTED_DIRECTION,
            group_col="condition",
            outcome_col="outcome",
            subject_col="participant_id",
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed,
        )

        normalized = normalize_v13_result(
            result
        )

        normalized["exception"] = None
        normalized["exception_type"] = None

        return normalized

    except Exception as exc:
        return {
            "raw_result_type": None,
            "point_estimate": None,
            "ci_low": None,
            "ci_high": None,
            "ci_available": False,
            "bootstrap_valid": None,
            "bootstrap_valid_rate": None,
            "bootstrap_requested": n_bootstrap,
            "bootstrap_available": None,
            "bootstrap_error": None,
            "bootstrap_error_status": (
                "indeterminable"
            ),
            "validation_valid": None,
            "reason": "exception",
            "available": False,
            "raw_result": None,
            "exception": str(exc),
            "exception_type": type(exc).__name__,
        }


# ======================================================================
# ÉVALUATION DE LA COUVERTURE
# ======================================================================

def coverage_status(
    true_effect: Optional[float],
    ci_low: Optional[float],
    ci_high: Optional[float],
) -> Optional[bool]:
    """
    Détermine si l'intervalle couvre le paramètre vrai.

    Si le paramètre vrai ou l'IC est indisponible :
    résultat = None.

    Une couverture indisponible n'est pas convertie en False
    à ce niveau. Le résumé pourra ensuite distinguer :
        - couvert ;
        - non couvert ;
        - indéterminable.
    """

    if (
        true_effect is None
        or ci_low is None
        or ci_high is None
    ):
        return None

    return (
        ci_low <= true_effect <= ci_high
    )


# ======================================================================
# UNE SIMULATION
# ======================================================================

def run_one_simulation(
    *,
    family: str,
    n: int,
    target_dz: float,
    missing_rate: float,
    simulation_seed: int,
    validation_seed: int,
    n_bootstrap: int,
) -> List[Dict[str, Any]]:
    """
    Exécute une simulation complète pour un scénario.
    """

    simulation_rng = np.random.default_rng(
        simulation_seed
    )

    differences, generation_metadata = (
        generate_differences(
            simulation_rng,
            n=n,
            family=family,
            target_dz=target_dz,
        )
    )

    df = build_paired_dataframe(
        differences=differences,
        missing_rate=missing_rate,
        rng=simulation_rng,
    )

    observed_differences, preparation_metadata = (
        extract_observed_differences(
            df
        )
    )

    results: List[Dict[str, Any]] = []

    for metric in METRICS:
        true_effect = true_effect_for_metric(
            metric,
            generation_metadata,
        )

        validation = call_v13_validation(
            df=df,
            metric=metric,
            bootstrap_seed=validation_seed,
            n_bootstrap=n_bootstrap,
        )

        coverage = coverage_status(
            true_effect=true_effect,
            ci_low=validation[
                "ci_low"
            ],
            ci_high=validation[
                "ci_high"
            ],
        )

        if (
            validation["point_estimate"]
            is not None
            and true_effect is not None
        ):
            point_error = (
                validation[
                    "point_estimate"
                ]
                - true_effect
            )
        else:
            point_error = None

        if (
            point_error is not None
        ):
            squared_error = (
                point_error ** 2
            )
        else:
            squared_error = None

        row = {
            "family": family,
            "n_target": n,
            "target_dz": target_dz,
            "missing_rate": missing_rate,
            "metric": metric,

            "simulation_seed": (
                simulation_seed
            ),
            "validation_seed": (
                validation_seed
            ),

            "n_generated": n,
            "n_prepared": (
                preparation_metadata[
                    "n_prepared"
                ]
            ),
            "n_complete": (
                preparation_metadata[
                    "n_complete"
                ]
            ),

            "true_raw_effect": (
                generation_metadata[
                    "true_raw_effect"
                ]
            ),
            "true_dz": (
                generation_metadata[
                    "true_dz"
                ]
            ),
            "true_sd": (
                generation_metadata[
                    "true_sd"
                ]
            ),

            "point_estimate": (
                validation[
                    "point_estimate"
                ]
            ),
            "point_error": point_error,
            "squared_error": squared_error,

            "ci_low": (
                validation[
                    "ci_low"
                ]
            ),
            "ci_high": (
                validation[
                    "ci_high"
                ]
            ),

            "ci_width": (
                (
                    validation[
                        "ci_high"
                    ]
                    - validation[
                        "ci_low"
                    ]
                )
                if (
                    validation[
                        "ci_low"
                    ]
                    is not None
                    and validation[
                        "ci_high"
                    ]
                    is not None
                )
                else None
            ),

            "ci_available": (
                validation[
                    "ci_available"
                ]
            ),

            "bootstrap_valid": (
                validation[
                    "bootstrap_valid"
                ]
            ),
            "bootstrap_requested": (
                validation[
                    "bootstrap_requested"
                ]
            ),
            "bootstrap_valid_rate": (
                validation[
                    "bootstrap_valid_rate"
                ]
            ),
            "bootstrap_available": (
                validation[
                    "bootstrap_available"
                ]
            ),
            "bootstrap_error_status": (
                validation[
                    "bootstrap_error_status"
                ]
            ),

            "validation_valid": (
                validation[
                    "validation_valid"
                ]
            ),

            "coverage": coverage,

            "threshold": (
                threshold_for_metric(
                    metric
                )
            ),

            "direction": (
                EXPECTED_DIRECTION
            ),

            "reason": (
                validation[
                    "reason"
                ]
            ),

            "exception": (
                validation[
                    "exception"
                ]
            ),
            "exception_type": (
                validation[
                    "exception_type"
                ]
            ),
        }

        results.append(row)

    return results


# ======================================================================
# RÉSUMÉ DES SIMULATIONS
# ======================================================================

def summarize_details(
    details: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produit un résumé par :

        famille × n × target_dz × missing_rate × métrique

    Les cas où le paramètre vrai est indéfini sont exclus du calcul
    de couverture.
    """

    group_columns = [
        "family",
        "n_target",
        "target_dz",
        "missing_rate",
        "metric",
    ]

    rows: List[Dict[str, Any]] = []

    for keys, group in details.groupby(
        group_columns,
        dropna=False,
    ):
        (
            family,
            n_target,
            target_dz,
            missing_rate,
            metric,
        ) = keys

        n_total = len(group)

        true_defined = (
            group["true_raw_effect"]
            .notna()
            if metric == "raw_mean_difference"
            else group["true_dz"].notna()
        )

        defined_group = group[
            true_defined
        ].copy()

        n_defined = len(
            defined_group
        )

        coverage_defined = (
            defined_group[
                "coverage"
            ].dropna()
        )

        n_covered = int(
            (coverage_defined == True).sum()
        )

        n_not_covered = int(
            (coverage_defined == False).sum()
        )

        n_coverage_indeterminable = (
            n_defined
            - n_covered
            - n_not_covered
        )

        if n_defined > 0:
            coverage_rate = (
                n_covered
                / n_defined
            )
        else:
            coverage_rate = None

        point_available = (
            defined_group[
                "point_estimate"
            ].notna()
        )

        n_point_estimate = int(
            point_available.sum()
        )

        if n_point_estimate > 0:
            errors = (
                defined_group.loc[
                    point_available,
                    "point_error"
                ]
            )

            squared_errors = (
                defined_group.loc[
                    point_available,
                    "squared_error"
                ]
            )

            bias = float(
                errors.mean()
            )

            rmse = float(
                math.sqrt(
                    squared_errors.mean()
                )
            )
        else:
            bias = None
            rmse = None

        ci_available = (
            defined_group[
                "ci_available"
            ]
            .fillna(False)
        )

        n_ci_available = int(
            ci_available.sum()
        )

        ci_available_rate = (
            n_ci_available
            / n_defined
            if n_defined > 0
            else None
        )

        bootstrap_available = (
            defined_group[
                "bootstrap_available"
            ]
        )

        n_bootstrap_available = int(
            (
                bootstrap_available
                == True
            ).sum()
        )

        bootstrap_available_rate = (
            n_bootstrap_available
            / n_defined
            if n_defined > 0
            else None
        )

        bootstrap_indeterminable = (
            defined_group[
                "bootstrap_error_status"
            ]
            == "indeterminable"
        )

        n_bootstrap_indeterminable = int(
            bootstrap_indeterminable.sum()
        )

        bootstrap_rates = (
            pd.to_numeric(
                defined_group[
                    "bootstrap_valid_rate"
                ],
                errors="coerce",
            )
            .dropna()
        )

        mean_bootstrap_valid_rate = (
            float(
                bootstrap_rates.mean()
            )
            if len(
                bootstrap_rates
            )
            else None
        )

        ci_widths = (
            pd.to_numeric(
                defined_group[
                    "ci_width"
                ],
                errors="coerce",
            )
            .dropna()
        )

        mean_ci_width = (
            float(
                ci_widths.mean()
            )
            if len(
                ci_widths
            )
            else None
        )

        median_ci_width = (
            float(
                ci_widths.median()
            )
            if len(
                ci_widths
            )
            else None
        )

        validation_errors = (
            defined_group[
                "exception"
            ]
            .notna()
        )

        n_validation_errors = int(
            validation_errors.sum()
        )

        validation_valid_values = (
            defined_group[
                "validation_valid"
            ]
            .dropna()
        )

        n_validation_valid_true = int(
            (
                validation_valid_values
                == True
            ).sum()
        )

        n_validation_valid_false = int(
            (
                validation_valid_values
                == False
            ).sum()
        )

        row = {
            "family": family,
            "n_target": int(n_target),
            "target_dz": float(target_dz),
            "missing_rate": float(
                missing_rate
            ),
            "metric": metric,

            "n_total": n_total,
            "n_defined": n_defined,

            "n_covered": n_covered,
            "n_not_covered": (
                n_not_covered
            ),
            "n_coverage_indeterminable": (
                n_coverage_indeterminable
            ),
            "coverage_rate": (
                coverage_rate
            ),

            "n_point_estimate": (
                n_point_estimate
            ),
            "point_estimate_rate": (
                (
                    n_point_estimate
                    / n_defined
                )
                if n_defined > 0
                else None
            ),

            "bias": bias,
            "rmse": rmse,

            "n_ci_available": (
                n_ci_available
            ),
            "ci_available_rate": (
                ci_available_rate
            ),

            "mean_ci_width": (
                mean_ci_width
            ),
            "median_ci_width": (
                median_ci_width
            ),

            "n_bootstrap_available": (
                n_bootstrap_available
            ),
            "bootstrap_available_rate": (
                bootstrap_available_rate
            ),

            "n_bootstrap_indeterminable": (
                n_bootstrap_indeterminable
            ),

            "mean_bootstrap_valid_rate": (
                mean_bootstrap_valid_rate
            ),

            "n_validation_errors": (
                n_validation_errors
            ),

            "n_validation_valid_true": (
                n_validation_valid_true
            ),
            "n_validation_valid_false": (
                n_validation_valid_false
            ),
        }

        rows.append(row)

    return pd.DataFrame(rows)


# ======================================================================
# AUDIT DE STABILITÉ
# ======================================================================

def run_stability_audit(
    *,
    seed: int,
    n_datasets: int,
    n_seeds: int,
    n_bootstrap: int,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Audit de stabilité :

    - jeux de données FIXES ;
    - seuls les seeds bootstrap changent ;
    - plusieurs métriques ;
    - plusieurs scénarios.

    Objectif :
    mesurer la variabilité de l'IC et de la décision lorsque
    le dataset reste identique.
    """

    details_rows: List[Dict[str, Any]] = []

    dataset_summary_rows: List[
        Dict[str, Any]
    ] = []

    stability_summary_rows: List[
        Dict[str, Any]
    ] = []

    scenario_index = 0

    for family in FAMILIES:
        for n in N_VALUES:
            for target_dz in TARGET_DZ_VALUES:
                for missing_rate in MISSING_RATES:

                    scenario_index += 1

                    scenario_seed = (
                        seed
                        + 10_000_000
                        + scenario_index * 10_000
                    )

                    dataset_rng = (
                        np.random.default_rng(
                            scenario_seed
                        )
                    )

                    for dataset_index in range(
                        n_datasets
                    ):
                        dataset_seed = int(
                            dataset_rng.integers(
                                0,
                                2**63 - 1,
                            )
                        )

                        differences, generation_metadata = (
                            generate_differences(
                                dataset_rng,
                                n=n,
                                family=family,
                                target_dz=target_dz,
                            )
                        )

                        df = (
                            build_paired_dataframe(
                                differences,
                                missing_rate,
                                dataset_rng,
                            )
                        )

                        for metric in METRICS:

                            true_effect = (
                                true_effect_for_metric(
                                    metric,
                                    generation_metadata,
                                )
                            )

                            dataset_results: List[
                                Dict[str, Any]
                            ] = []

                            for seed_index in range(
                                n_seeds
                            ):

                                bootstrap_seed = int(
                                    seed
                                    + 100_000_000
                                    + scenario_index
                                    * 1_000_000
                                    + dataset_index
                                    * 10_000
                                    + seed_index
                                )

                                result = (
                                    call_v13_validation(
                                        df=df,
                                        metric=metric,
                                        bootstrap_seed=(
                                            bootstrap_seed
                                        ),
                                        n_bootstrap=(
                                            n_bootstrap
                                        ),
                                    )
                                )

                                coverage = (
                                    coverage_status(
                                        true_effect=(
                                            true_effect
                                        ),
                                        ci_low=(
                                            result[
                                                "ci_low"
                                            ]
                                        ),
                                        ci_high=(
                                            result[
                                                "ci_high"
                                            ]
                                        ),
                                    )
                                )

                                row = {
                                    "family": family,
                                    "n_target": n,
                                    "target_dz": (
                                        target_dz
                                    ),
                                    "missing_rate": (
                                        missing_rate
                                    ),
                                    "metric": metric,

                                    "dataset_index": (
                                        dataset_index
                                    ),
                                    "dataset_seed": (
                                        dataset_seed
                                    ),
                                    "bootstrap_seed": (
                                        bootstrap_seed
                                    ),

                                    "n_generated": (
                                        n
                                    ),
                                    "true_effect": (
                                        true_effect
                                    ),

                                    "point_estimate": (
                                        result[
                                            "point_estimate"
                                        ]
                                    ),
                                    "ci_low": (
                                        result[
                                            "ci_low"
                                        ]
                                    ),
                                    "ci_high": (
                                        result[
                                            "ci_high"
                                        ]
                                    ),
                                    "ci_width": (
                                        (
                                            result[
                                                "ci_high"
                                            ]
                                            - result[
                                                "ci_low"
                                            ]
                                        )
                                        if (
                                            result[
                                                "ci_low"
                                            ]
                                            is not None
                                            and result[
                                                "ci_high"
                                            ]
                                            is not None
                                        )
                                        else None
                                    ),

                                    "ci_available": (
                                        result[
                                            "ci_available"
                                        ]
                                    ),

                                    "bootstrap_valid": (
                                        result[
                                            "bootstrap_valid"
                                        ]
                                    ),
                                    "bootstrap_valid_rate": (
                                        result[
                                            "bootstrap_valid_rate"
                                        ]
                                    ),
                                    "bootstrap_available": (
                                        result[
                                            "bootstrap_available"
                                        ]
                                    ),

                                    "validation_valid": (
                                        result[
                                            "validation_valid"
                                        ]
                                    ),

                                    "coverage": (
                                        coverage
                                    ),

                                    "exception": (
                                        result[
                                            "exception"
                                        ]
                                    ),
                                    "exception_type": (
                                        result[
                                            "exception_type"
                                        ]
                                    ),
                                }

                                details_rows.append(
                                    row
                                )

                                dataset_results.append(
                                    row
                                )

                            dataset_group = pd.DataFrame(
                                dataset_results
                            )

                            ci_lows = pd.to_numeric(
                                dataset_group[
                                    "ci_low"
                                ],
                                errors="coerce",
                            ).dropna()

                            ci_highs = pd.to_numeric(
                                dataset_group[
                                    "ci_high"
                                ],
                                errors="coerce",
                            ).dropna()

                            ci_widths = pd.to_numeric(
                                dataset_group[
                                    "ci_width"
                                ],
                                errors="coerce",
                            ).dropna()

                            point_estimates = pd.to_numeric(
                                dataset_group[
                                    "point_estimate"
                                ],
                                errors="coerce",
                            ).dropna()

                            coverage_values = (
                                dataset_group[
                                    "coverage"
                                ]
                                .dropna()
                            )

                            ci_available_rate = (
                                float(
                                    dataset_group[
                                        "ci_available"
                                    ]
                                    .fillna(False)
                                    .mean()
                                )
                                if len(
                                    dataset_group
                                )
                                else float("nan")
                            )

                            bootstrap_available_rate = (
                                float(
                                    dataset_group[
                                        "bootstrap_available"
                                    ]
                                    .dropna()
                                    .mean()
                                )
                                if dataset_group[
                                    "bootstrap_available"
                                ].notna().any()
                                else float("nan")
                            )

                            validation_error_rate = (
                                float(
                                    dataset_group[
                                        "exception"
                                    ]
                                    .notna()
                                    .mean()
                                )
                                if len(
                                    dataset_group
                                )
                                else float("nan")
                            )

                            if (
                                len(ci_lows)
                                >= 2
                            ):
                                ci_low_sd = float(
                                    ci_lows.std(
                                        ddof=1
                                    )
                                )
                            else:
                                ci_low_sd = float(
                                    "nan"
                                )

                            if (
                                len(ci_highs)
                                >= 2
                            ):
                                ci_high_sd = float(
                                    ci_highs.std(
                                        ddof=1
                                    )
                                )
                            else:
                                ci_high_sd = float(
                                    "nan"
                                )

                            if (
                                len(ci_widths)
                                >= 2
                            ):
                                ci_width_sd = float(
                                    ci_widths.std(
                                        ddof=1
                                    )
                                )
                            else:
                                ci_width_sd = float(
                                    "nan"
                                )

                            coverage_rate = (
                                float(
                                    (
                                        coverage_values
                                        == True
                                    ).mean()
                                )
                                if len(
                                    coverage_values
                                )
                                else float("nan")
                            )

                            point_sd = (
                                float(
                                    point_estimates.std(
                                        ddof=1
                                    )
                                )
                                if len(
                                    point_estimates
                                ) >= 2
                                else float("nan")
                            )

                            dataset_summary_rows.append(
                                {
                                    "family": family,
                                    "n_target": n,
                                    "target_dz": (
                                        target_dz
                                    ),
                                    "missing_rate": (
                                        missing_rate
                                    ),
                                    "metric": metric,

                                    "dataset_index": (
                                        dataset_index
                                    ),
                                    "dataset_seed": (
                                        dataset_seed
                                    ),

                                    "n_bootstrap_seeds": (
                                        n_seeds
                                    ),

                                    "ci_available_rate": (
                                        ci_available_rate
                                    ),
                                    "bootstrap_available_rate": (
                                        bootstrap_available_rate
                                    ),

                                    "coverage_rate": (
                                        coverage_rate
                                    ),

                                    "ci_low_mean": (
                                        float(
                                            ci_lows.mean()
                                        )
                                        if len(
                                            ci_lows
                                        )
                                        else float(
                                            "nan"
                                        )
                                    ),
                                    "ci_low_sd": (
                                        ci_low_sd
                                    ),

                                    "ci_high_mean": (
                                        float(
                                            ci_highs.mean()
                                        )
                                        if len(
                                            ci_highs
                                        )
                                        else float(
                                            "nan"
                                        )
                                    ),
                                    "ci_high_sd": (
                                        ci_high_sd
                                    ),

                                    "ci_width_mean": (
                                        float(
                                            ci_widths.mean()
                                        )
                                        if len(
                                            ci_widths
                                        )
                                        else float(
                                            "nan"
                                        )
                                    ),
                                    "ci_width_sd": (
                                        ci_width_sd
                                    ),

                                    "point_estimate_mean": (
                                        float(
                                            point_estimates.mean()
                                        )
                                        if len(
                                            point_estimates
                                        )
                                        else float(
                                            "nan"
                                        )
                                    ),
                                    "point_estimate_sd": (
                                        point_sd
                                    ),

                                    "validation_error_rate": (
                                        validation_error_rate
                                    ),
                                }
                            )

    details_df = pd.DataFrame(
        details_rows
    )

    dataset_summary_df = pd.DataFrame(
        dataset_summary_rows
    )

    summary_group_columns = [
        "family",
        "n_target",
        "target_dz",
        "missing_rate",
        "metric",
    ]

    for keys, group in dataset_summary_df.groupby(
        summary_group_columns,
        dropna=False,
    ):
        (
            family,
            n_target,
            target_dz,
            missing_rate,
            metric,
        ) = keys

        def mean_or_nan(
            column: str,
        ) -> float:
            values = pd.to_numeric(
                group[column],
                errors="coerce",
            ).dropna()

            if len(values) == 0:
                return float("nan")

            return float(
                values.mean()
            )

        def sd_or_nan(
            column: str,
        ) -> float:
            values = pd.to_numeric(
                group[column],
                errors="coerce",
            ).dropna()

            if len(values) < 2:
                return float("nan")

            return float(
                values.std(
                    ddof=1
                )
            )

        def min_or_nan(
            column: str,
        ) -> float:
            values = pd.to_numeric(
                group[column],
                errors="coerce",
            ).dropna()

            if len(values) == 0:
                return float("nan")

            return float(
                values.min()
            )

        def max_or_nan(
            column: str,
        ) -> float:
            values = pd.to_numeric(
                group[column],
                errors="coerce",
            ).dropna()

            if len(values) == 0:
                return float("nan")

            return float(
                values.max()
            )

        stability_summary_rows.append(
            {
                "family": family,
                "n_target": int(
                    n_target
                ),
                "target_dz": float(
                    target_dz
                ),
                "missing_rate": float(
                    missing_rate
                ),
                "metric": metric,

                "n_datasets": len(
                    group
                ),

                "mean_ci_available_rate": (
                    mean_or_nan(
                        "ci_available_rate"
                    )
                ),
                "min_ci_available_rate": (
                    min_or_nan(
                        "ci_available_rate"
                    )
                ),

                "mean_bootstrap_available_rate": (
                    mean_or_nan(
                        "bootstrap_available_rate"
                    )
                ),

                "mean_coverage_rate": (
                    mean_or_nan(
                        "coverage_rate"
                    )
                ),

                "mean_ci_low_sd": (
                    mean_or_nan(
                        "ci_low_sd"
                    )
                ),
                "mean_ci_high_sd": (
                    mean_or_nan(
                        "ci_high_sd"
                    )
                ),
                "mean_ci_width_sd": (
                    mean_or_nan(
                        "ci_width_sd"
                    )
                ),

                "mean_point_estimate_sd": (
                    mean_or_nan(
                        "point_estimate_sd"
                    )
                ),

                "mean_validation_error_rate": (
                    mean_or_nan(
                        "validation_error_rate"
                    )
                ),

                "between_dataset_sd_ci_low": (
                    sd_or_nan(
                        "ci_low_mean"
                    )
                ),
                "between_dataset_sd_ci_high": (
                    sd_or_nan(
                        "ci_high_mean"
                    )
                ),
                "between_dataset_sd_ci_width": (
                    sd_or_nan(
                        "ci_width_mean"
                    )
                ),

                "min_dataset_coverage_rate": (
                    min_or_nan(
                        "coverage_rate"
                    )
                ),
                "max_dataset_coverage_rate": (
                    max_or_nan(
                        "coverage_rate"
                    )
                ),
            }
        )

    stability_summary_df = pd.DataFrame(
        stability_summary_rows
    )

    return (
        details_df,
        dataset_summary_df,
        stability_summary_df,
    )


# ======================================================================
# RAPPORT GLOBAL
# ======================================================================

def build_global_report(
    details: pd.DataFrame,
    summary: pd.DataFrame,
    stability_summary: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Produit les indicateurs globaux de l'audit.
    """

    report: Dict[str, Any] = {}

    report["n_simulation_rows"] = int(
        len(details)
    )

    report["n_summary_rows"] = int(
        len(summary)
    )

    report["n_stability_summary_rows"] = int(
        len(stability_summary)
    )

    report["n_exceptions"] = int(
        details[
            "exception"
        ]
        .notna()
        .sum()
    )

    report["n_bootstrap_indeterminable"] = int(
        (
            details[
                "bootstrap_error_status"
            ]
            == "indeterminable"
        ).sum()
    )

    report["n_ci_unavailable"] = int(
        (
            details[
                "ci_available"
            ]
            != True
        ).sum()
    )

    defined = details[
        (
            (
                details["metric"]
                == "raw_mean_difference"
            )
            & details[
                "true_raw_effect"
            ].notna()
        )
        |
        (
            (
                details["metric"]
                == "cohen_dz"
            )
            & details[
                "true_dz"
            ].notna()
        )
    ]

    report["n_defined_estimands"] = int(
        len(defined)
    )

    coverage_values = (
        defined[
            "coverage"
        ]
        .dropna()
    )

    report["n_coverage_defined"] = int(
        len(
            coverage_values
        )
    )

    report["global_coverage"] = (
        float(
            (
                coverage_values
                == True
            ).mean()
        )
        if len(
            coverage_values
        )
        else None
    )

    report["global_coverage_noncovered_rate"] = (
        float(
            (
                coverage_values
                == False
            ).mean()
        )
        if len(
            coverage_values
        )
        else None
    )

    point_values = pd.to_numeric(
        defined[
            "point_estimate"
        ],
        errors="coerce",
    )

    report["n_point_estimates"] = int(
        point_values.notna().sum()
    )

    report["point_estimate_exposure_rate"] = (
        float(
            point_values.notna().mean()
        )
        if len(
            point_values
        )
        else None
    )

    errors = pd.to_numeric(
        defined[
            "point_error"
        ],
        errors="coerce",
    ).dropna()

    squared_errors = pd.to_numeric(
        defined[
            "squared_error"
        ],
        errors="coerce",
    ).dropna()

    report["global_bias"] = (
        float(
            errors.mean()
        )
        if len(
            errors
        )
        else None
    )

    report["global_rmse"] = (
        float(
            math.sqrt(
                squared_errors.mean()
            )
        )
        if len(
            squared_errors
        )
        else None
    )

    ci_available = (
        defined[
            "ci_available"
        ]
        .fillna(False)
    )

    report["ci_availability_rate"] = (
        float(
            ci_available.mean()
        )
        if len(
            ci_available
        )
        else None
    )

    bootstrap_available = (
        defined[
            "bootstrap_available"
        ]
        .dropna()
    )

    report["bootstrap_availability_rate"] = (
        float(
            bootstrap_available.mean()
        )
        if len(
            bootstrap_available
        )
        else None
    )

    if len(
        stability_summary
    ):
        stability_errors = pd.to_numeric(
            stability_summary[
                "mean_validation_error_rate"
            ],
            errors="coerce",
        ).dropna()

        report[
            "stability_mean_validation_error_rate"
        ] = (
            float(
                stability_errors.mean()
            )
            if len(
                stability_errors
            )
            else None
        )

        stability_ci = pd.to_numeric(
            stability_summary[
                "mean_ci_available_rate"
            ],
            errors="coerce",
        ).dropna()

        report[
            "stability_mean_ci_available_rate"
        ] = (
            float(
                stability_ci.mean()
            )
            if len(
                stability_ci
            )
            else None
        )

    else:
        report[
            "stability_mean_validation_error_rate"
        ] = None

        report[
            "stability_mean_ci_available_rate"
        ] = None

    return report


# ======================================================================
# AFFICHAGE
# ======================================================================

def print_environment_report(
    environment: Dict[str, Any],
) -> None:

    print()
    print("=" * 72)
    print("ENVIRONNEMENT V13.1")
    print("=" * 72)

    print(
        f"Module       : {environment['module_path']}"
    )

    print(
        f"Version      : {environment['version']}"
    )

    print(
        f"Version cible: "
        f"{environment['expected_version']}"
    )

    print(
        "Version OK   : "
        f"{environment['version_ok']}"
    )

    if environment[
        "missing_functions"
    ]:
        print(
            "Fonctions absentes : "
            + ", ".join(
                environment[
                    "missing_functions"
                ]
            )
        )
    else:
        print(
            "Fonctions requises : OK"
        )

    print(
        "Environnement OK : "
        f"{environment['environment_ok']}"
    )


def print_global_report(
    report: Dict[str, Any],
) -> None:

    print()
    print("=" * 72)
    print("RÉSULTAT GLOBAL DE L'AUDIT")
    print("=" * 72)

    print(
        "Lignes de simulations : "
        f"{report['n_simulation_rows']}"
    )

    print(
        "Estimands définis      : "
        f"{report['n_defined_estimands']}"
    )

    print(
        "IC disponibles         : "
        f"{report['ci_availability_rate']}"
    )

    print(
        "Bootstrap disponibles  : "
        f"{report['bootstrap_availability_rate']}"
    )

    print(
        "Couverture globale     : "
        f"{report['global_coverage']}"
    )

    print(
        "Biais global           : "
        f"{report['global_bias']}"
    )

    print(
        "RMSE global            : "
        f"{report['global_rmse']}"
    )

    print(
        "Erreurs V13.1          : "
        f"{report['n_exceptions']}"
    )

    print(
        "Bootstrap indéterminable : "
        f"{report['n_bootstrap_indeterminable']}"
    )

    print(
        "IC indisponibles       : "
        f"{report['n_ci_unavailable']}"
    )

    print()
    print(
        "ATTENTION : ces indicateurs sont descriptifs."
    )
    print(
        "La décision finale doit être prise à partir"
    )
    print(
        "des résumés par scénario et de l'audit de stabilité."
    )


# ======================================================================
# ARGUMENTS
# ======================================================================

def parse_arguments() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Audit Monte Carlo de plasticity_v13_1."
        )
    )

    parser.add_argument(
        "--n-simulations",
        type=int,
        default=DEFAULT_N_SIMULATIONS,
        help=(
            "Nombre de simulations par scénario."
        ),
    )

    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_N_BOOTSTRAP,
        help=(
            "Nombre de réplications bootstrap "
            "par validation V13.1."
        ),
    )

    parser.add_argument(
        "--stability-datasets",
        type=int,
        default=DEFAULT_STABILITY_DATASETS,
        help=(
            "Nombre de jeux de données fixes "
            "pour l'audit de stabilité."
        ),
    )

    parser.add_argument(
        "--stability-seeds",
        type=int,
        default=DEFAULT_STABILITY_SEEDS,
        help=(
            "Nombre de seeds bootstrap par jeu "
            "de données fixe."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            "Seed globale."
        ),
    )

    parser.add_argument(
        "--output-prefix",
        type=str,
        default="audit_monte_carlo_v13_1",
        help=(
            "Préfixe des fichiers CSV de sortie."
        ),
    )

    parser.add_argument(
        "--skip-stability",
        action="store_true",
        help=(
            "Ne pas exécuter l'audit de stabilité."
        ),
    )

    return parser.parse_args()


# ======================================================================
# MAIN
# ======================================================================

def main() -> int:

    args = parse_arguments()

    if args.n_simulations < 1:
        print(
            "ERREUR : --n-simulations doit être >= 1."
        )
        return 2

    if args.n_bootstrap < 1:
        print(
            "ERREUR : --n-bootstrap doit être >= 1."
        )
        return 2

    if args.stability_datasets < 1:
        print(
            "ERREUR : --stability-datasets doit être >= 1."
        )
        return 2

    if args.stability_seeds < 1:
        print(
            "ERREUR : --stability-seeds doit être >= 1."
        )
        return 2

    environment = (
        verify_v13_environment()
    )

    print_environment_report(
        environment
    )

    if not environment[
        "environment_ok"
    ]:
        print()
        print(
            "AUDIT ARRÊTÉ : environnement V13.1 invalide."
        )
        return 1

    n_scenarios = (
        len(FAMILIES)
        * len(N_VALUES)
        * len(TARGET_DZ_VALUES)
        * len(MISSING_RATES)
    )

    total_simulations = (
        n_scenarios
        * args.n_simulations
    )

    total_validation_calls = (
        total_simulations
        * len(METRICS)
    )

    print()
    print("=" * 72)
    print("CONFIGURATION DE L'AUDIT MONTE CARLO")
    print("=" * 72)

    print(
        f"Scénarios                  : {n_scenarios}"
    )

    print(
        f"Simulations / scénario    : "
        f"{args.n_simulations}"
    )

    print(
        f"Simulations totales       : "
        f"{total_simulations}"
    )

    print(
        f"Métriques                 : "
        f"{len(METRICS)}"
    )

    print(
        f"Appels V13.1 attendus     : "
        f"{total_validation_calls}"
    )

    print(
        f"Bootstrap / validation    : "
        f"{args.n_bootstrap}"
    )

    print(
        f"Seuil raw                  : "
        f"{MIN_EFFECT_RAW_MEAN_DIFFERENCE}"
    )

    print(
        f"Seuil Cohen dz             : "
        f"{MIN_EFFECT_COHEN_DZ}"
    )

    print(
        f"Direction                  : "
        f"{EXPECTED_DIRECTION}"
    )

    print(
        f"Seed                       : "
        f"{args.seed}"
    )

    print()
    print(
        "Démarrage Monte Carlo..."
    )

    details_rows: List[
        Dict[str, Any]
    ] = []

    audit_start = time.time()

    simulation_counter = 0

    for family_index, family in enumerate(
        FAMILIES
    ):

        for n_index, n in enumerate(
            N_VALUES
        ):

            for dz_index, target_dz in enumerate(
                TARGET_DZ_VALUES
            ):

                for missing_index, missing_rate in enumerate(
                    MISSING_RATES
                ):

                    scenario_index = (
                        (
                            (
                                (
                                    family_index
                                    * len(N_VALUES)
                                    + n_index
                                )
                                * len(
                                    TARGET_DZ_VALUES
                                )
                                + dz_index
                            )
                            * len(
                                MISSING_RATES
                            )
                            + missing_index
                        )
                    )

                    print()
                    print(
                        f"[SCÉNARIO "
                        f"{scenario_index + 1}/"
                        f"{n_scenarios}] "
                        f"family={family}, "
                        f"n={n}, "
                        f"dz={target_dz}, "
                        f"missing={missing_rate}"
                    )

                    for simulation_index in range(
                        args.n_simulations
                    ):

                        simulation_counter += 1

                        simulation_seed = (
                            args.seed
                            + (
                                scenario_index
                                * 1_000_000
                            )
                            + simulation_index
                        )

                        validation_seed = (
                            args.seed
                            + 10_000_000
                            + (
                                scenario_index
                                * 1_000_000
                            )
                            + simulation_index
                        )

                        rows = (
                            run_one_simulation(
                                family=family,
                                n=n,
                                target_dz=target_dz,
                                missing_rate=missing_rate,
                                simulation_seed=(
                                    simulation_seed
                                ),
                                validation_seed=(
                                    validation_seed
                                ),
                                n_bootstrap=(
                                    args.n_bootstrap
                                ),
                            )
                        )

                        details_rows.extend(
                            rows
                        )

                    elapsed = (
                        time.time()
                        - audit_start
                    )

                    print(
                        f"    terminé — "
                        f"{args.n_simulations} simulations — "
                        f"{elapsed:.1f} s"
                    )

    details = pd.DataFrame(
        details_rows
    )

    summary = summarize_details(
        details
    )

    details_path = (
        f"{args.output_prefix}"
        "_details.csv"
    )

    summary_path = (
        f"{args.output_prefix}"
        "_summary.csv"
    )

    details.to_csv(
        details_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print()
    print("=" * 72)
    print("MONTE CARLO TERMINÉ")
    print("=" * 72)

    print(
        f"Fichier détails : "
        f"{os.path.abspath(details_path)}"
    )

    print(
        f"Fichier résumé  : "
        f"{os.path.abspath(summary_path)}"
    )

    stability_details_path = None
    stability_dataset_summary_path = None
    stability_summary_path = None

    if not args.skip_stability:

        print()
        print("=" * 72)
        print("AUDIT DE STABILITÉ")
        print("=" * 72)

        print(
            f"Jeux de données fixes : "
            f"{args.stability_datasets}"
        )

        print(
            f"Seeds bootstrap       : "
            f"{args.stability_seeds}"
        )

        (
            stability_details,
            stability_dataset_summary,
            stability_summary,
        ) = run_stability_audit(
            seed=args.seed,
            n_datasets=(
                args.stability_datasets
            ),
            n_seeds=(
                args.stability_seeds
            ),
            n_bootstrap=(
                args.n_bootstrap
            ),
        )

        stability_details_path = (
            f"{args.output_prefix}"
            "_stability_details.csv"
        )

        stability_dataset_summary_path = (
            f"{args.output_prefix}"
            "_stability_dataset_summary.csv"
        )

        stability_summary_path = (
            f"{args.output_prefix}"
            "_stability_summary.csv"
        )

        stability_details.to_csv(
            stability_details_path,
            index=False,
        )

        stability_dataset_summary.to_csv(
            stability_dataset_summary_path,
            index=False,
        )

        stability_summary.to_csv(
            stability_summary_path,
            index=False,
        )

        print()
        print(
            "Stabilité terminée."
        )

        print(
            "Détails : "
            f"{os.path.abspath(stability_details_path)}"
        )

        print(
            "Résumé par dataset : "
            f"{os.path.abspath(stability_dataset_summary_path)}"
        )

        print(
            "Résumé stabilité : "
            f"{os.path.abspath(stability_summary_path)}"
        )

    else:
        stability_summary = pd.DataFrame()

        print()
        print(
            "Audit de stabilité ignoré."
        )

    global_report = build_global_report(
        details=details,
        summary=summary,
        stability_summary=(
            stability_summary
        ),
    )

    print_global_report(
        global_report
    )

    # --------------------------------------------------------------
    # RAPPORT TEXTE
    # --------------------------------------------------------------

    report_path = (
        f"{args.output_prefix}"
        "_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as report_file:

        report_file.write(
            "AUDIT MONTE CARLO V13.1\n"
        )
        report_file.write(
            "=" * 72
            + "\n\n"
        )

        report_file.write(
            f"Module : "
            f"{environment['module_path']}\n"
        )

        report_file.write(
            f"Version : "
            f"{environment['version']}\n"
        )

        report_file.write(
            f"Version attendue : "
            f"{EXPECTED_V13_VERSION}\n\n"
        )

        report_file.write(
            "CONFIGURATION\n"
        )
        report_file.write(
            "-" * 72
            + "\n"
        )

        report_file.write(
            f"n_simulations = "
            f"{args.n_simulations}\n"
        )

        report_file.write(
            f"n_bootstrap = "
            f"{args.n_bootstrap}\n"
        )

        report_file.write(
            f"raw threshold = "
            f"{MIN_EFFECT_RAW_MEAN_DIFFERENCE}\n"
        )

        report_file.write(
            f"dz threshold = "
            f"{MIN_EFFECT_COHEN_DZ}\n"
        )

        report_file.write(
            f"direction = "
            f"{EXPECTED_DIRECTION}\n"
        )

        report_file.write(
            f"seed = "
            f"{args.seed}\n\n"
        )

        report_file.write(
            "RESULTATS GLOBAUX\n"
        )
        report_file.write(
            "-" * 72
            + "\n"
        )

        for key, value in (
            global_report.items()
        ):
            report_file.write(
                f"{key} = {value}\n"
            )

        report_file.write(
            "\n"
        )

        report_file.write(
            "INTERPRETATION\n"
        )
        report_file.write(
            "-" * 72
            + "\n"
        )

        report_file.write(
            "Ce fichier ne constitue pas une preuve "
            "de validite universelle de V13.1.\n"
        )

        report_file.write(
            "Il documente le comportement de V13.1 "
            "dans les scenarios simules.\n"
        )

        report_file.write(
            "Les cas a estimand indefini doivent etre "
            "interpretes comme tels et non comme des echecs.\n"
        )

        report_file.write(
            "Une couverture faible, des erreurs d'execution "
            "ou une indisponibilite systematique des IC "
            "doivent faire l'objet d'une analyse par scenario.\n"
        )

    print()
    print(
        f"Rapport texte : "
        f"{os.path.abspath(report_path)}"
    )

    print()
    print("=" * 72)
    print("AUDIT TERMINÉ")
    print("=" * 72)

    print(
        "Les résultats statistiques sont maintenant "
        "dans les fichiers CSV."
    )

    return 0


if __name__ == "__main__":
    sys.exit(
        main()
                            )
