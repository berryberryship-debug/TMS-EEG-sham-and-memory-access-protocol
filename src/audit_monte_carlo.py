# audit_monte_carlo.py
#
# Audit Monte Carlo de la validation statistique V13.1.
#
# Deux métriques d'effet appariées :
#   - différence moyenne brute ;
#   - Cohen dz.
#
# Le bootstrap est celui de plasticity_v13_1.py :
#   - rééchantillonnage des participants ;
#   - différence control - perturbed ;
#   - intervalle percentile ;
#   - minimum de réplications valides imposé par V13.1.
#
# L'audit appelle directement :
#   prepare_paired_data()
#   validate_manipulation()
#
# Aucune estimation ponctuelle n'est reconstruite indépendamment
# de la sortie V13.1.
#
# Familles :
#   normal
#   skewed
#   heavy_tail
#   outlier
#   low_variance
#   constant
#
# n :
#   2, 3, 5, 10, 20, 50
#
# target_dz :
#   0.0, 0.2, 0.5, 0.8
#
# Missingness :
#   0 %, 10 %
#
# Seuils préenregistrés :
#   raw_mean_difference = 0.3
#   cohen_dz             = 0.5
#
# Direction attendue :
#   control_gt_perturbed
#
# IMPORTANT :
# Le volume par défaut est volontairement identique au protocole
# initial, mais il est très élevé :
#
#   288 scénarios
#   x 5000 simulations
#   x 2 métriques
#   x 5000 réplications bootstrap
#
# soit potentiellement des milliards de rééchantillonnages.
#
# Le script estime le volume avant exécution et exige --force-large
# pour lancer une configuration dépassant le seuil de sécurité.
#
# Les résultats sont écrits dans :
#
#   <prefix>_details.csv
#   <prefix>_summary.csv
#   <prefix>_stability_details.csv
#   <prefix>_stability_dataset_summary.csv
#   <prefix>_stability_summary.csv
#   <prefix>_report.txt
#
# Version de référence :
#   plasticity_v13_1.__version__ == "13.1"


from __future__ import annotations


import argparse
import math
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


import numpy as np
import pandas as pd


try:
    import plasticity_v13_1 as v13
except ImportError as exc:
    raise SystemExit(
        "Impossible d'importer plasticity_v13_1.py. "
        "Le fichier doit être accessible depuis le même répertoire "
        "que cet audit."
    ) from exc


# ============================================================
# CONFIGURATION DU PROTOCOLE
# ============================================================

PROTOCOL_VERSION = "V13.1-MC-AUDIT"

EXPECTED_V13_VERSION = "13.1"

FAMILIES = (
    "normal",
    "skewed",
    "heavy_tail",
    "outlier",
    "low_variance",
    "constant",
)

SAMPLE_SIZES = (
    2,
    3,
    5,
    10,
    20,
    50,
)

TARGET_DZ = (
    0.0,
    0.2,
    0.5,
    0.8,
)

MISSINGNESS_LEVELS = (
    0.0,
    0.10,
)

EFFECT_METRICS = (
    "raw_mean_difference",
    "cohen_dz",
)

MIN_EFFECT_BY_METRIC = {
    "raw_mean_difference": 0.3,
    "cohen_dz": 0.5,
}

EXPECTED_DIRECTION = "control_gt_perturbed"

CI_LEVEL = 0.95

NAN_POLICY = "omit_trials"

MIN_VALID_PER_CONDITION = 1

DEFAULT_N_SIMULATIONS = 5000

DEFAULT_N_BOOTSTRAP = 5000

DEFAULT_SEED = 20261128

DEFAULT_N_STABILITY_DATASETS = 5

DEFAULT_N_STABILITY_BOOTSTRAP_SEEDS = 100

# Le V13.1 accepte >= 1000.
MIN_AUDIT_BOOTSTRAP = 1000

# Limite de sécurité pour éviter un lancement accidentel
# représentant un nombre gigantesque de rééchantillonnages.
MAX_ESTIMATED_BOOTSTRAP_RESAMPLES = 100_000_000

# Les détails complets peuvent être volumineux.
WRITE_DETAILS = True


# ============================================================
# OUTILS GÉNÉRAUX
# ============================================================

def _is_nan(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _safe_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")

    return result if math.isfinite(result) else float("nan")


def _safe_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None

    try:
        return bool(value)
    except Exception:
        return None


def _format_pct(value: Any) -> str:
    value = _safe_float(value)

    if not math.isfinite(value):
        return "NA"

    return f"{100.0 * value:.2f}%"


def _format_float(value: Any, digits: int = 6) -> str:
    value = _safe_float(value)

    if not math.isfinite(value):
        return "NA"

    return f"{value:.{digits}f}"


def _safe_relative_seed(base_seed: int, *components: int) -> int:
    """
    Construit un seed déterministe sans dépendre de hash().
    """

    value = int(base_seed) & 0xFFFFFFFF

    for component in components:
        value = (
            value * 1664525
            + int(component) * 1013904223
            + 374761393
        ) & 0xFFFFFFFF

    return int(value)


def _metric_threshold(metric: str) -> float:
    if metric not in MIN_EFFECT_BY_METRIC:
        raise ValueError(
            f"Métrique inconnue : {metric}"
        )

    return float(MIN_EFFECT_BY_METRIC[metric])


# ============================================================
# VALIDATION DE L'ENVIRONNEMENT V13.1
# ============================================================

def validate_v13_environment() -> None:
    """
    Vérifie explicitement que l'audit utilise bien V13.1.

    L'audit ne tente pas de fonctionner avec une API approximative.
    """

    observed_version = getattr(
        v13,
        "__version__",
        None,
    )

    if observed_version != EXPECTED_V13_VERSION:
        raise RuntimeError(
            "Version incompatible de plasticity_v13_1 : "
            f"{observed_version!r}. "
            f"Version attendue : {EXPECTED_V13_VERSION!r}."
        )

    required_functions = (
        "prepare_paired_data",
        "validate_manipulation",
    )

    missing = [
        name
        for name in required_functions
        if not hasattr(v13, name)
    ]

    if missing:
        raise RuntimeError(
            "API V13.1 incomplète. Fonctions absentes : "
            f"{missing}"
        )


# ============================================================
# GÉNÉRATION DES DIFFÉRENCES VRAIES
# ============================================================

def generate_differences(
    family: str,
    n: int,
    target_dz: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, Optional[float]]:
    """
    Génère les différences vraies :

        difference = control - perturbed

    Retourne :

        differences
        true_raw_effect
        true_dz

    Pour les familles non constantes, target_dz représente
    la taille d'effet théorique visée.

    Pour la famille constant :
        - la différence est constante ;
        - la différence moyenne est définie ;
        - Cohen dz est mathématiquement indéfini.
    """

    if family not in FAMILIES:
        raise ValueError(
            f"Famille inconnue : {family}"
        )

    if n < 2:
        raise ValueError(
            "n doit être >= 2."
        )

    if family == "normal":
        true_sd = 1.0

        centered_noise = rng.normal(
            loc=0.0,
            scale=true_sd,
            size=n,
        )

        differences = (
            centered_noise
            + target_dz * true_sd
        )

        true_raw_effect = target_dz * true_sd
        true_dz = target_dz

    elif family == "skewed":
        true_sd = 1.0

        centered_noise = (
            rng.exponential(
                scale=1.0,
                size=n,
            )
            - 1.0
        )

        differences = (
            centered_noise
            + target_dz * true_sd
        )

        true_raw_effect = target_dz * true_sd
        true_dz = target_dz

    elif family == "heavy_tail":
        true_sd = 1.0

        # t(df=3) possède une variance théorique de 3.
        # Division par sqrt(3) donne une variance théorique 1.
        centered_noise = (
            rng.standard_t(
                df=3,
                size=n,
            )
            / math.sqrt(3.0)
        )

        differences = (
            centered_noise
            + target_dz * true_sd
        )

        true_raw_effect = target_dz * true_sd
        true_dz = target_dz

    elif family == "outlier":
        # Mélange :
        #   98 % : bruit normal de variance 0.5
        #    2 % : valeurs ±5
        #
        # La variance totale théorique est :
        #
        #   0.98 * 0.5 + 0.02 * 25 = 0.99
        #
        # Cette famille constitue donc un stress-test
        # de sensibilité aux observations extrêmes.
        #
        # La moyenne théorique du bruit reste nulle.

        p_outlier = 0.02
        outlier_amplitude = 5.0
        base_sd = math.sqrt(0.5)

        is_outlier = (
            rng.random(size=n) < p_outlier
        )

        centered_noise = rng.normal(
            loc=0.0,
            scale=base_sd,
            size=n,
        )

        signs = rng.choice(
            np.array([-1.0, 1.0]),
            size=n,
        )

        centered_noise[is_outlier] = (
            signs[is_outlier]
            * outlier_amplitude
        )

        # Ecart-type théorique du mélange.
        theoretical_variance = (
            (1.0 - p_outlier) * 0.5
            + p_outlier * outlier_amplitude**2
        )

        true_sd = math.sqrt(
            theoretical_variance
        )

        differences = (
            centered_noise
            + target_dz * true_sd
        )

        true_raw_effect = target_dz * true_sd
        true_dz = target_dz

    elif family == "low_variance":
        true_sd = 1e-6

        centered_noise = rng.normal(
            loc=0.0,
            scale=true_sd,
            size=n,
        )

        differences = (
            centered_noise
            + target_dz * true_sd
        )

        true_raw_effect = target_dz * true_sd
        true_dz = target_dz

    elif family == "constant":
        # Ici Cohen dz n'est pas défini car sd = 0.
        #
        # La différence moyenne brute reste définie.
        #
        # target_dz est conservé comme étiquette de scénario
        # mais n'est PAS présenté comme un Cohen dz réel.
        differences = np.full(
            n,
            float(target_dz),
            dtype=float,
        )

        true_raw_effect = float(target_dz)
        true_dz = None

    else:
        raise AssertionError(
            "Famille non traitée."
        )

    differences = np.asarray(
        differences,
        dtype=float,
    )

    if differences.shape != (n,):
        raise RuntimeError(
            "La génération des différences a produit "
            "une forme inattendue."
        )

    if not np.isfinite(differences).all():
        raise RuntimeError(
            "La génération des différences a produit "
            "des valeurs non finies."
        )

    return (
        differences,
        float(true_raw_effect),
        (
            None
            if true_dz is None
            else float(true_dz)
        ),
    )


# ============================================================
# CONSTRUCTION DU DATAFRAME LONG
# ============================================================

def build_paired_dataframe(
    differences: np.ndarray,
    missingness: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Construit le format long attendu directement par V13.1 :

        participant
        plasticity
        plasticity_index

    Le contrôle contient les différences générées.
    Le groupe perturbé contient zéro.

    Ainsi :

        control - perturbed
        =
        differences

    La missingness est appliquée au niveau cellule,
    indépendamment pour chaque observation.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    n = len(differences)

    participants = np.arange(
        1,
        n + 1,
        dtype=int,
    )

    control = pd.DataFrame({
        "participant": participants,
        "plasticity": (
            "plasticity_control"
        ),
        "plasticity_index": differences,
    })

    perturbed = pd.DataFrame({
        "participant": participants,
        "plasticity": (
            "plasticity_perturbed"
        ),
        "plasticity_index": np.zeros(
            n,
            dtype=float,
        ),
    })

    data = pd.concat(
        [control, perturbed],
        ignore_index=True,
    )

    if missingness > 0:
        missing_mask = (
            rng.random(len(data))
            < missingness
        )

        data.loc[
            missing_mask,
            "plasticity_index",
        ] = np.nan

    return data


# ============================================================
# EXTRACTION DE LA SORTIE V13.1
# ============================================================

def run_v13_validation(
    df: pd.DataFrame,
    metric: str,
    bootstrap_seed: int,
    n_bootstrap: int,
) -> Dict[str, Any]:
    """
    Appelle directement validate_manipulation().

    Aucun alias de noms de paramètres ou de résultats n'est utilisé.
    """

    threshold = _metric_threshold(
        metric
    )

    result = v13.validate_manipulation(
        df=df,
        plasticity_col="plasticity_index",
        group_col="plasticity",
        participant_col="participant",
        min_effect=threshold,
        effect_metric=metric,
        expected_direction=(
            EXPECTED_DIRECTION
        ),
        nan_policy=NAN_POLICY,
        min_valid_per_condition=(
            MIN_VALID_PER_CONDITION
        ),
        ci_level=CI_LEVEL,
        n_bootstrap=n_bootstrap,
        seed=bootstrap_seed,
    )

    if not isinstance(result, dict):
        raise TypeError(
            "validate_manipulation() doit retourner "
            "un dictionnaire."
        )

    return result


# ============================================================
# CONTRÔLE DU SCHÉMA DE SORTIE V13.1
# ============================================================

REQUIRED_RESULT_KEYS = {
    "effect_value",
    "effect_metric",
    "effect_threshold",
    "ci_available",
    "ci_low",
    "ci_high",
    "n_bootstrap_requested",
    "n_bootstrap_valid",
    "bootstrap_valid_rate",
    "valide",
}


def validate_result_schema(
    result: Dict[str, Any],
) -> None:
    """
    Refuse silencieusement les sorties incompatibles.

    Cela évite de transformer une modification de V13.1
    en résultat artificiellement valide de l'audit.
    """

    missing = (
        REQUIRED_RESULT_KEYS
        - set(result.keys())
    )

    if missing:
        raise RuntimeError(
            "Schéma de sortie V13.1 incompatible. "
            f"Clés manquantes : {sorted(missing)}"
        )


# ============================================================
# UNE SIMULATION
# ============================================================

def run_one_simulation(
    family: str,
    n: int,
    target_dz: float,
    missingness: float,
    simulation_index: int,
    base_seed: int,
    n_bootstrap: int,
) -> List[Dict[str, Any]]:
    """
    Exécute une simulation pour les deux métriques.

    Une seule base de données simulée est utilisée pour les deux
    métriques, ce qui permet une comparaison appariée des métriques
    sur exactement le même jeu de données.

    Le seed bootstrap varie avec la métrique, afin que les deux
    appels V13.1 n'utilisent pas exactement la même séquence
    bootstrap.
    """

    data_seed = _safe_relative_seed(
        base_seed,
        simulation_index,
        17,
    )

    rng = np.random.default_rng(
        data_seed
    )

    differences, true_raw_effect, true_dz = (
        generate_differences(
            family=family,
            n=n,
            target_dz=target_dz,
            rng=rng,
        )
    )

    missing_seed = _safe_relative_seed(
        base_seed,
        simulation_index,
        31,
    )

    missing_rng = np.random.default_rng(
        missing_seed
    )

    df = build_paired_dataframe(
        differences=differences,
        missingness=missingness,
        rng=missing_rng,
    )

    rows: List[Dict[str, Any]] = []

    for metric_index, metric in enumerate(
        EFFECT_METRICS
    ):
        true_effect = (
            true_raw_effect
            if metric == "raw_mean_difference"
            else (
                float(true_dz)
                if true_dz is not None
                else float("nan")
            )
        )

        estimand_defined = math.isfinite(
            true_effect
        )

        bootstrap_seed = _safe_relative_seed(
            base_seed,
            simulation_index,
            101 + metric_index,
        )

        row: Dict[str, Any] = {
            "protocol_version": (
                PROTOCOL_VERSION
            ),
            "v13_version": (
                getattr(
                    v13,
                    "__version__",
                    None,
                )
            ),
            "family": family,
            "n": int(n),
            "target_dz": float(target_dz),
            "missingness": float(
                missingness
            ),
            "simulation": int(
                simulation_index
            ),
            "metric": metric,
            "true_effect": (
                float(true_effect)
                if estimand_defined
                else float("nan")
            ),
            "estimand_defined": bool(
                estimand_defined
            ),
            "min_effect": (
                _metric_threshold(metric)
            ),
            "expected_direction": (
                EXPECTED_DIRECTION
            ),
            "n_bootstrap_requested_audit": (
                int(n_bootstrap)
            ),
            "bootstrap_seed": int(
                bootstrap_seed
            ),
            "status": "error",
            "error_type": None,
            "error_message": None,
            "point_estimate": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "ci_available": False,
            "ci_width": float("nan"),
            "n_bootstrap_requested_v13": (
                float("nan")
            ),
            "n_bootstrap_valid": (
                float("nan")
            ),
            "bootstrap_valid_rate": (
                float("nan")
            ),
            "validated": None,
            "coverage": (
                False
                if estimand_defined
                else None
            ),
            "point_error": float("nan"),
            "squared_error": float("nan"),
            "n_complete_participants": (
                float("nan")
            ),
        }

        try:
            result = run_v13_validation(
                df=df,
                metric=metric,
                bootstrap_seed=(
                    bootstrap_seed
                ),
                n_bootstrap=n_bootstrap,
            )

            validate_result_schema(
                result
            )

            point_estimate = _safe_float(
                result["effect_value"]
            )

            ci_low = _safe_float(
                result["ci_low"]
            )

            ci_high = _safe_float(
                result["ci_high"]
            )

            ci_available = bool(
                result["ci_available"]
            )

            if (
                ci_available
                and math.isfinite(ci_low)
                and math.isfinite(ci_high)
            ):
                ci_width = (
                    ci_high - ci_low
                )
            else:
                ci_width = float("nan")

            if (
                estimand_defined
                and math.isfinite(
                    point_estimate
                )
            ):
                point_error = (
                    point_estimate
                    - true_effect
                )

                squared_error = (
                    point_error**2
                )

            else:
                point_error = float(
                    "nan"
                )

                squared_error = float(
                    "nan"
                )

            if estimand_defined:
                coverage = bool(
                    ci_available
                    and math.isfinite(
                        ci_low
                    )
                    and math.isfinite(
                        ci_high
                    )
                    and (
                        ci_low
                        <= true_effect
                        <= ci_high
                    )
                )
            else:
                coverage = None

            row.update({
                "status": "ok",
                "point_estimate": (
                    point_estimate
                ),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "ci_available": (
                    ci_available
                ),
                "ci_width": ci_width,
                "n_bootstrap_requested_v13": (
                    _safe_float(
                        result[
                            "n_bootstrap_requested"
                        ]
                    )
                ),
                "n_bootstrap_valid": (
                    _safe_float(
                        result[
                            "n_bootstrap_valid"
                        ]
                    )
                ),
                "bootstrap_valid_rate": (
                    _safe_float(
                        result[
                            "bootstrap_valid_rate"
                        ]
                    )
                ),
                "validated": _safe_bool(
                    result["valide"]
                ),
                "coverage": coverage,
                "point_error": (
                    point_error
                ),
                "squared_error": (
                    squared_error
                ),
                "n_complete_participants": (
                    _safe_float(
                        result.get(
                            "n_complete_participants",
                            result.get(
                                "n",
                                np.nan,
                            ),
                        )
                    )
                ),
            })

        except Exception as exc:
            row.update({
                "status": "error",
                "error_type": (
                    type(exc).__name__
                ),
                "error_message": (
                    str(exc)
                ),
            })

        rows.append(row)

    return rows


# ============================================================
# SCÉNARIOS
# ============================================================

def iter_scenarios() -> Iterable[
    Tuple[int, str, int, float, float]
]:
    """
    Retourne :

        scenario_index,
        family,
        n,
        target_dz,
        missingness
    """

    scenario_index = 0

    for family in FAMILIES:
        for n in SAMPLE_SIZES:
            for target_dz in TARGET_DZ:
                for missingness in (
                    MISSINGNESS_LEVELS
                ):
                    yield (
                        scenario_index,
                        family,
                        n,
                        target_dz,
                        missingness,
                    )

                    scenario_index += 1


def count_scenarios() -> int:
    return (
        len(FAMILIES)
        * len(SAMPLE_SIZES)
        * len(TARGET_DZ)
        * len(MISSINGNESS_LEVELS)
    )


# ============================================================
# ESTIMATION DE LA CHARGE
# ============================================================

def estimate_workload(
    n_simulations: int,
    n_bootstrap: int,
    stability: bool,
    n_stability_datasets: int,
    n_stability_bootstrap_seeds: int,
) -> Dict[str, int]:
    scenarios = count_scenarios()

    main_validation_calls = (
        scenarios
        * n_simulations
        * len(EFFECT_METRICS)
    )

    main_bootstrap_resamples = (
        main_validation_calls
        * n_bootstrap
    )

    if stability:
        stability_validation_calls = (
            scenarios
            * n_stability_datasets
            * n_stability_bootstrap_seeds
            * len(EFFECT_METRICS)
        )

        stability_bootstrap_resamples = (
            stability_validation_calls
            * n_bootstrap
        )
    else:
        stability_validation_calls = 0
        stability_bootstrap_resamples = 0

    return {
        "scenarios": scenarios,
        "main_validation_calls": (
            main_validation_calls
        ),
        "main_bootstrap_resamples": (
            main_bootstrap_resamples
        ),
        "stability_validation_calls": (
            stability_validation_calls
        ),
        "stability_bootstrap_resamples": (
            stability_bootstrap_resamples
        ),
        "total_validation_calls": (
            main_validation_calls
            + stability_validation_calls
        ),
        "total_bootstrap_resamples": (
            main_bootstrap_resamples
            + stability_bootstrap_resamples
        ),
    }


def print_workload(
    workload: Dict[str, int],
) -> None:
    print()
    print("=" * 72)
    print("CHARGE ESTIMÉE")
    print("=" * 72)

    print(
        f"Scénarios : "
        f"{workload['scenarios']:,}"
    )

    print(
        "Appels V13.1 — Monte Carlo : "
        f"{workload['main_validation_calls']:,}"
    )

    print(
        "Réplications bootstrap — Monte Carlo : "
        f"{workload['main_bootstrap_resamples']:,}"
    )

    print(
        "Appels V13.1 — stabilité : "
        f"{workload['stability_validation_calls']:,}"
    )

    print(
        "Réplications bootstrap — stabilité : "
        f"{workload['stability_bootstrap_resamples']:,}"
    )

    print(
        "Appels V13.1 — total : "
        f"{workload['total_validation_calls']:,}"
    )

    print(
        "Réplications bootstrap — total : "
        f"{workload['total_bootstrap_resamples']:,}"
    )

    print("=" * 72)


# ============================================================
# RÉSUMÉ MONTE CARLO
# ============================================================

def summarize_details(
    details: pd.DataFrame,
) -> pd.DataFrame:
    """
    Résume chaque cellule expérimentale.

    La couverture est calculée de deux façons :

        coverage_unconditional :
            nombre d'IC couvrants / nombre d'estimands définis.

            Un IC indisponible compte donc comme non couvrant.

        coverage_conditional :
            nombre d'IC couvrants / nombre d'IC disponibles.

            Cette métrique répond à une autre question :
            la couverture conditionnellement à la disponibilité
            de l'IC.

    Les deux sont conservées pour éviter de masquer les IC
    indisponibles.
    """

    group_cols = [
        "family",
        "n",
        "target_dz",
        "missingness",
        "metric",
    ]

    rows: List[Dict[str, Any]] = []

    for keys, group in details.groupby(
        group_cols,
        dropna=False,
    ):
        family, n, target_dz, missingness, metric = (
            keys
        )

        estimand_defined = (
            group["estimand_defined"]
            == True
        )

        n_total = len(group)

        n_defined = int(
            estimand_defined.sum()
        )

        status_ok = (
            group["status"]
            == "ok"
        )

        n_ok = int(
            status_ok.sum()
        )

        n_errors = (
            n_total - n_ok
        )

        ci_available = (
            status_ok
            & group["ci_available"].fillna(
                False
            )
        )

        n_ci_available = int(
            ci_available.sum()
        )

        coverage_series = group.loc[
            estimand_defined,
            "coverage",
        ]

        coverage_unconditional_n = int(
            coverage_series.fillna(
                False
            ).sum()
        )

        coverage_unconditional_den = (
            n_defined
        )

        coverage_unconditional = (
            coverage_unconditional_n
            / coverage_unconditional_den
            if coverage_unconditional_den
            else float("nan")
        )

        conditional_coverage = (
            group.loc[
                estimand_defined
                & ci_available,
                "coverage",
            ]
            .dropna()
        )

        coverage_conditional_n = int(
            conditional_coverage.sum()
        )

        coverage_conditional_den = (
            len(
                conditional_coverage
            )
        )

        coverage_conditional = (
            coverage_conditional_n
            / coverage_conditional_den
            if coverage_conditional_den
            else float("nan")
        )

        point = group.loc[
            estimand_defined
            & status_ok,
            "point_estimate",
        ].dropna()

        errors = group.loc[
            estimand_defined
            & status_ok,
            "point_error",
        ].dropna()

        squared_errors = group.loc[
            estimand_defined
            & status_ok,
            "squared_error",
        ].dropna()

        ci_widths = group.loc[
            ci_available,
            "ci_width",
        ].dropna()

        bootstrap_rates = group.loc[
            status_ok,
            "bootstrap_valid_rate",
        ].dropna()

        validated = group.loc[
            status_ok,
            "validated",
        ].dropna()

        rows.append({
            "family": family,
            "n": int(n),
            "target_dz": float(
                target_dz
            ),
            "missingness": float(
                missingness
            ),
            "metric": metric,
            "n_total": n_total,
            "n_estimand_defined": (
                n_defined
            ),
            "n_status_ok": n_ok,
            "n_errors": n_errors,
            "error_rate": (
                n_errors / n_total
                if n_total
                else float("nan")
            ),
            "n_point_estimate_available": (
                len(point)
            ),
            "point_estimate_rate": (
                len(point) / n_defined
                if n_defined
                else float("nan")
            ),
            "n_ci_available": (
                n_ci_available
            ),
            "ci_availability_rate": (
                n_ci_available
                / n_defined
                if n_defined
                else float("nan")
            ),
            "coverage_unconditional": (
                coverage_unconditional
            ),
            "coverage_unconditional_n": (
                coverage_unconditional_n
            ),
            "coverage_unconditional_den": (
                coverage_unconditional_den
            ),
            "coverage_conditional": (
                coverage_conditional
            ),
            "coverage_conditional_n": (
                coverage_conditional_n
            ),
            "coverage_conditional_den": (
                coverage_conditional_den
            ),
            "mean_point_estimate": (
                point.mean()
                if len(point)
                else float("nan")
            ),
            "bias": (
                errors.mean()
                if len(errors)
                else float("nan")
            ),
            "rmse": (
                math.sqrt(
                    squared_errors.mean()
                )
                if len(squared_errors)
                else float("nan")
            ),
            "mean_ci_width": (
                ci_widths.mean()
                if len(ci_widths)
                else float("nan")
            ),
            "median_ci_width": (
                ci_widths.median()
                if len(ci_widths)
                else float("nan")
            ),
            "mean_bootstrap_valid_rate": (
                bootstrap_rates.mean()
                if len(
                    bootstrap_rates
                )
                else float("nan")
            ),
            "validation_rate": (
                validated.mean()
                if len(validated)
                else float("nan")
            ),
        })

    return pd.DataFrame(
        rows
    ).sort_values(
        group_cols
    ).reset_index(
        drop=True
    )


# ============================================================
# AUDIT DE STABILITÉ
# ============================================================

def run_stability_audit(
    base_seed: int,
    n_bootstrap: int,
    n_datasets: int,
    n_bootstrap_seeds: int,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Audit de stabilité.

    Pour chaque scénario :

        - plusieurs jeux de données fixes ;
        - plusieurs seeds bootstrap sur chaque jeu fixe.

    Le jeu de données ne change donc pas lorsque le seed bootstrap
    change.

    Cette structure permet de distinguer :

        variation entre jeux de données
        de
        variation induite par le bootstrap.

    Le point estimateur doit être identique pour tous les seeds
    bootstrap sur un même jeu de données.
    """

    detail_rows: List[Dict[str, Any]] = []

    dataset_summary_rows: List[Dict[str, Any]] = []

    global_counter = 0

    for (
        scenario_index,
        family,
        n,
        target_dz,
        missingness,
    ) in iter_scenarios():

        for dataset_index in range(
            n_datasets
        ):
            dataset_seed = (
                _safe_relative_seed(
                    base_seed,
                    7000,
                    scenario_index,
                    dataset_index,
                )
            )

            data_rng = np.random.default_rng(
                dataset_seed
            )

            differences, true_raw_effect, true_dz = (
                generate_differences(
                    family=family,
                    n=n,
                    target_dz=target_dz,
                    rng=data_rng,
                )
            )

            missing_seed = (
                _safe_relative_seed(
                    base_seed,
                    8000,
                    scenario_index,
                    dataset_index,
                )
            )

            missing_rng = (
                np.random.default_rng(
                    missing_seed
                )
            )

            df = build_paired_dataframe(
                differences=differences,
                missingness=missingness,
                rng=missing_rng,
            )

            for metric_index, metric in enumerate(
                EFFECT_METRICS
            ):
                true_effect = (
                    true_raw_effect
                    if metric
                    == "raw_mean_difference"
                    else (
                        float(true_dz)
                        if true_dz
                        is not None
                        else float("nan")
                    )
                )

                estimand_defined = (
                    math.isfinite(
                        true_effect
                    )
                )

                point_values = []

                ci_low_values = []

                ci_high_values = []

                ci_width_values = []

                coverage_values = []

                availability_values = []

                bootstrap_rate_values = []

                validation_values = []

                error_count = 0

                for bootstrap_index in range(
                    n_bootstrap_seeds
                ):
                    bootstrap_seed = (
                        _safe_relative_seed(
                            base_seed,
                            9000,
                            scenario_index,
                            dataset_index,
                            metric_index,
                            bootstrap_index,
                        )
                    )

                    try:
                        result = (
                            run_v13_validation(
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

                        validate_result_schema(
                            result
                        )

                        point_estimate = (
                            _safe_float(
                                result[
                                    "effect_value"
                                ]
                            )
                        )

                        ci_low = (
                            _safe_float(
                                result[
                                    "ci_low"
                                ]
                            )
                        )

                        ci_high = (
                            _safe_float(
                                result[
                                    "ci_high"
                                ]
                            )
                        )

                        ci_available = bool(
                            result[
                                "ci_available"
                            ]
                        )

                        if (
                            ci_available
                            and math.isfinite(
                                ci_low
                            )
                            and math.isfinite(
                                ci_high
                            )
                        ):
                            ci_width = (
                                ci_high
                                - ci_low
                            )
                        else:
                            ci_width = (
                                float("nan")
                            )

                        if (
                            estimand_defined
                            and ci_available
                            and math.isfinite(
                                ci_low
                            )
                            and math.isfinite(
                                ci_high
                            )
                        ):
                            coverage = bool(
                                ci_low
                                <= true_effect
                                <= ci_high
                            )
                        else:
                            coverage = (
                                False
                                if estimand_defined
                                else None
                            )

                        point_values.append(
                            point_estimate
                        )

                        ci_low_values.append(
                            ci_low
                        )

                        ci_high_values.append(
                            ci_high
                        )

                        ci_width_values.append(
                            ci_width
                        )

                        coverage_values.append(
                            coverage
                        )

                        availability_values.append(
                            ci_available
                        )

                        bootstrap_rate_values.append(
                            _safe_float(
                                result[
                                    "bootstrap_valid_rate"
                                ]
                            )
                        )

                        validation_values.append(
                            _safe_bool(
                                result[
                                    "valide"
                                ]
                            )
                        )

                        detail_rows.append({
                            "scenario_index": (
                                scenario_index
                            ),
                            "family": family,
                            "n": int(n),
                            "target_dz": (
                                float(
                                    target_dz
                                )
                            ),
                            "missingness": (
                                float(
                                    missingness
                                )
                            ),
                            "dataset_index": (
                                dataset_index
                            ),
                            "dataset_seed": (
                                dataset_seed
                            ),
                            "metric": metric,
                            "bootstrap_index": (
                                bootstrap_index
                            ),
                            "bootstrap_seed": (
                                bootstrap_seed
                            ),
                            "true_effect": (
                                true_effect
                            ),
                            "estimand_defined": (
                                estimand_defined
                            ),
                            "status": "ok",
                            "point_estimate": (
                                point_estimate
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
                            "coverage": (
                                coverage
                            ),
                            "bootstrap_valid_rate": (
                                _safe_float(
                                    result[
                                        "bootstrap_valid_rate"
                                    ]
                                )
                            ),
                            "validated": (
                                _safe_bool(
                                    result[
                                        "valide"
                                    ]
                                )
                            ),
                            "error_type": None,
                            "error_message": None,
                        })

                    except Exception as exc:
                        error_count += 1

                        point_values.append(
                            float("nan")
                        )

                        ci_low_values.append(
                            float("nan")
                        )

                        ci_high_values.append(
                            float("nan")
                        )

                        ci_width_values.append(
                            float("nan")
                        )

                        availability_values.append(
                            False
                        )

                        bootstrap_rate_values.append(
                            float("nan")
                        )

                        validation_values.append(
                            None
                        )

                        coverage_values.append(
                            (
                                False
                                if estimand_defined
                                else None
                            )
                        )

                        detail_rows.append({
                            "scenario_index": (
                                scenario_index
                            ),
                            "family": family,
                            "n": int(n),
                            "target_dz": (
                                float(
                                    target_dz
                                )
                            ),
                            "missingness": (
                                float(
                                    missingness
                                )
                            ),
                            "dataset_index": (
                                dataset_index
                            ),
                            "dataset_seed": (
                                dataset_seed
                            ),
                            "metric": metric,
                            "bootstrap_index": (
                                bootstrap_index
                            ),
                            "bootstrap_seed": (
                                bootstrap_seed
                            ),
                            "true_effect": (
                                true_effect
                            ),
                            "estimand_defined": (
                                estimand_defined
                            ),
                            "status": "error",
                            "point_estimate": (
                                float("nan")
                            ),
                            "ci_low": (
                                float("nan")
                            ),
                            "ci_high": (
                                float("nan")
                            ),
                            "ci_width": (
                                float("nan")
                            ),
                            "ci_available": (
                                False
                            ),
                            "coverage": (
                                False
                                if estimand_defined
                                else None
                            ),
                            "bootstrap_valid_rate": (
                                float("nan")
                            ),
                            "validated": None,
                            "error_type": (
                                type(exc).__name__
                            ),
                            "error_message": (
                                str(exc)
                            ),
                        })

                point_array = np.asarray(
                    point_values,
                    dtype=float,
                )

                ci_low_array = np.asarray(
                    ci_low_values,
                    dtype=float,
                )

                ci_high_array = np.asarray(
                    ci_high_values,
                    dtype=float,
                )

                ci_width_array = np.asarray(
                    ci_width_values,
                    dtype=float,
                )

                availability_array = (
                    np.asarray(
                        availability_values,
                        dtype=bool,
                    )
                )

                bootstrap_rate_array = (
                    np.asarray(
                        bootstrap_rate_values,
                        dtype=float,
                    )
                )

                validation_array = [
                    value
                    for value
                    in validation_values
                    if value is not None
                ]

                coverage_array = [
                    value
                    for value
                    in coverage_values
                    if value is not None
                ]

                dataset_summary_rows.append({
                    "scenario_index": (
                        scenario_index
                    ),
                    "family": family,
                    "n": int(n),
                    "target_dz": (
                        float(
                            target_dz
                        )
                    ),
                    "missingness": (
                        float(
                            missingness
                        )
                    ),
                    "dataset_index": (
                        dataset_index
                    ),
                    "dataset_seed": (
                        dataset_seed
                    ),
                    "metric": metric,
                    "n_bootstrap_seeds": (
                        n_bootstrap_seeds
                    ),
                    "n_errors": (
                        error_count
                    ),
                    "error_rate": (
                        error_count
                        / n_bootstrap_seeds
                    ),
                    "point_estimate_mean": (
                        np.nanmean(
                            point_array
                        )
                        if np.isfinite(
                            point_array
                        ).any()
                        else float("nan")
                    ),
                    "point_estimate_sd_within_dataset": (
                        np.nanstd(
                            point_array,
                            ddof=1,
                        )
                        if np.isfinite(
                            point_array
                        ).sum() >= 2
                        else float("nan")
                    ),
                    "point_estimate_min": (
                        np.nanmin(
                            point_array
                        )
                        if np.isfinite(
                            point_array
                        ).any()
                        else float("nan")
                    ),
                    "point_estimate_max": (
                        np.nanmax(
                            point_array
                        )
                        if np.isfinite(
                            point_array
                        ).any()
                        else float("nan")
                    ),
                    "ci_low_sd": (
                        np.nanstd(
                            ci_low_array,
                            ddof=1,
                        )
                        if np.isfinite(
                            ci_low_array
                        ).sum() >= 2
                        else float("nan")
                    ),
                    "ci_high_sd": (
                        np.nanstd(
                            ci_high_array,
                            ddof=1,
                        )
                        if np.isfinite(
                            ci_high_array
                        ).sum() >= 2
                        else float("nan")
                    ),
                    "ci_width_mean": (
                        np.nanmean(
                            ci_width_array
                        )
                        if np.isfinite(
                            ci_width_array
                        ).any()
                        else float("nan")
                    ),
                    "ci_width_sd": (
                        np.nanstd(
                            ci_width_array,
                            ddof=1,
                        )
                        if np.isfinite(
                            ci_width_array
                        ).sum() >= 2
                        else float("nan")
                    ),
                    "ci_availability_rate": (
                        availability_array.mean()
                    ),
                    "bootstrap_valid_rate_mean": (
                        np.nanmean(
                            bootstrap_rate_array
                        )
                        if np.isfinite(
                            bootstrap_rate_array
                        ).any()
                        else float("nan")
                    ),
                    "coverage_unconditional": (
                        (
                            sum(
                                bool(x)
                                for x
                                in coverage_array
                            )
                            / len(
                                coverage_array
                            )
                        )
                        if (
                            estimand_defined
                            and coverage_array
                        )
                        else float("nan")
                    ),
                    "validation_rate": (
                        np.mean(
                            validation_array
                        )
                        if validation_array
                        else float("nan")
                    ),
                })

                global_counter += 1

                if (
                    global_counter % 10
                    == 0
                ):
                    print(
                        "Stabilité : "
                        f"{global_counter} "
                        "cellules dataset/métrique "
                        "traitées...",
                        flush=True,
                    )

    details = pd.DataFrame(
        detail_rows
    )

    dataset_summary = pd.DataFrame(
        dataset_summary_rows
    )

    summary = summarize_stability(
        dataset_summary
    )

    return (
        details,
        dataset_summary,
        summary,
    )


def summarize_stability(
    dataset_summary: pd.DataFrame,
) -> pd.DataFrame:
    group_cols = [
        "family",
        "n",
        "target_dz",
        "missingness",
        "metric",
    ]

    rows: List[Dict[str, Any]] = []

    for keys, group in dataset_summary.groupby(
        group_cols,
        dropna=False,
    ):
        (
            family,
            n,
            target_dz,
            missingness,
            metric,
        ) = keys

        point_within = group[
            "point_estimate_sd_within_dataset"
        ].dropna()

        ci_low_sd = group[
            "ci_low_sd"
        ].dropna()

        ci_high_sd = group[
            "ci_high_sd"
        ].dropna()

        ci_width_sd = group[
            "ci_width_sd"
        ].dropna()

        rows.append({
            "family": family,
            "n": int(n),
            "target_dz": float(
                target_dz
            ),
            "missingness": float(
                missingness
            ),
            "metric": metric,
            "n_fixed_datasets": (
                len(group)
            ),
            "mean_within_dataset_point_sd": (
                point_within.mean()
                if len(point_within)
                else float("nan")
            ),
            "max_within_dataset_point_sd": (
                point_within.max()
                if len(point_within)
                else float("nan")
            ),
            "mean_ci_low_sd": (
                ci_low_sd.mean()
                if len(ci_low_sd)
                else float("nan")
            ),
            "mean_ci_high_sd": (
                ci_high_sd.mean()
                if len(ci_high_sd)
                else float("nan")
            ),
            "mean_ci_width_sd": (
                ci_width_sd.mean()
                if len(ci_width_sd)
                else float("nan")
            ),
            "mean_ci_availability_rate": (
                group[
                    "ci_availability_rate"
                ].mean()
            ),
            "mean_error_rate": (
                group[
                    "error_rate"
                ].mean()
            ),
            "mean_bootstrap_valid_rate": (
                group[
                    "bootstrap_valid_rate_mean"
                ].mean()
            ),
            "mean_coverage_unconditional": (
                group[
                    "coverage_unconditional"
                ].mean()
            ),
        })

    return pd.DataFrame(
        rows
    ).sort_values(
        group_cols
    ).reset_index(
        drop=True
    )


# ============================================================
# RAPPORT GLOBAL
# ============================================================

def build_global_report(
    details: pd.DataFrame,
    summary: pd.DataFrame,
    stability_summary: Optional[pd.DataFrame],
    workload: Dict[str, int],
    args: argparse.Namespace,
) -> str:
    lines: List[str] = []

    lines.append(
        "AUDIT MONTE CARLO — PLASTICITY V13.1"
    )
    lines.append(
        "=" * 72
    )
    lines.append(
        ""
    )

    lines.append(
        f"Version protocole : {PROTOCOL_VERSION}"
    )
    lines.append(
        f"Version V13 : {getattr(v13, '__version__', 'NA')}"
    )
    lines.append(
        f"Seed principal : {args.seed}"
    )
    lines.append(
        f"Simulations / scénario : "
        f"{args.n_simulations}"
    )
    lines.append(
        f"Bootstrap / appel V13.1 : "
        f"{args.n_bootstrap}"
    )
    lines.append(
        f"Stabilité activée : "
        f"{args.stability}"
    )
    lines.append(
        ""
    )

    lines.append(
        "DIMENSIONS"
    )
    lines.append(
        "-" * 72
    )
    lines.append(
        f"Familles : {', '.join(FAMILIES)}"
    )
    lines.append(
        f"n : {', '.join(map(str, SAMPLE_SIZES))}"
    )
    lines.append(
        "target_dz : "
        + ", ".join(
            str(x)
            for x in TARGET_DZ
        )
    )
    lines.append(
        "missingness : "
        + ", ".join(
            _format_pct(x)
            for x in MISSINGNESS_LEVELS
        )
    )
    lines.append(
        "Métriques : "
        + ", ".join(EFFECT_METRICS)
    )
    lines.append(
        f"Direction : {EXPECTED_DIRECTION}"
    )
    lines.append(
        f"IC : {CI_LEVEL:.0%}"
    )
    lines.append(
        ""
    )

    lines.append(
        "SEUILS"
    )
    lines.append(
        "-" * 72
    )

    for metric, threshold in (
        MIN_EFFECT_BY_METRIC.items()
    ):
        lines.append(
            f"{metric} : {threshold}"
        )

    lines.append(
        ""
    )

    lines.append(
        "CHARGE"
    )
    lines.append(
        "-" * 72
    )

    for key, label in (
        (
            "scenarios",
            "Scénarios",
        ),
        (
            "main_validation_calls",
            "Appels V13.1 Monte Carlo",
        ),
        (
            "main_bootstrap_resamples",
            "Bootstrap Monte Carlo",
        ),
        (
            "stability_validation_calls",
            "Appels V13.1 stabilité",
        ),
        (
            "stability_bootstrap_resamples",
            "Bootstrap stabilité",
        ),
        (
            "total_validation_calls",
            "Appels V13.1 total",
        ),
        (
            "total_bootstrap_resamples",
            "Bootstrap total",
        ),
    ):
        lines.append(
            f"{label} : "
            f"{workload[key]:,}"
        )

    lines.append(
        ""
    )

    lines.append(
        "RÉSULTATS GLOBAUX"
    )
    lines.append(
        "-" * 72
    )

    n_rows = len(details)

    n_ok = int(
        (details["status"] == "ok")
        .sum()
    )

    n_errors = (
        n_rows - n_ok
    )

    n_defined = int(
        details[
            "estimand_defined"
        ].sum()
    )

    n_ci_available = int(
        (
            details[
                "ci_available"
            ].fillna(False)
        ).sum()
    )

    coverage_unconditional = (
        details.loc[
            details[
                "estimand_defined"
            ],
            "coverage",
        ]
        .fillna(False)
        .mean()
        if n_defined
        else float("nan")
    )

    coverage_conditional = (
        details.loc[
            details[
                "estimand_defined"
            ]
            & details[
                "ci_available"
            ].fillna(False),
            "coverage",
        ]
        .dropna()
        .mean()
        if (
            details[
                "estimand_defined"
            ]
            & details[
                "ci_available"
            ].fillna(False)
        ).sum()
        else float("nan")
    )

    point_errors = details.loc[
        details[
            "estimand_defined"
        ]
        & details[
            "status"
        ].eq("ok"),
        "point_error",
    ].dropna()

    squared_errors = details.loc[
        details[
            "estimand_defined"
        ]
        & details[
            "status"
        ].eq("ok"),
        "squared_error",
    ].dropna()

    lines.append(
        f"Observations audit : {n_rows:,}"
    )

    lines.append(
        f"Résultats V13.1 valides : "
        f"{n_ok:,}"
    )

    lines.append(
        f"Erreurs V13.1 : "
        f"{n_errors:,}"
    )

    lines.append(
        f"Estimands définis : "
        f"{n_defined:,}"
    )

    lines.append(
        f"IC disponibles : "
        f"{n_ci_available:,}"
    )

    lines.append(
        "Couverture inconditionnelle : "
        f"{_format_pct(coverage_unconditional)}"
    )

    lines.append(
        "Couverture conditionnelle : "
        f"{_format_pct(coverage_conditional)}"
    )

    lines.append(
        "Biais moyen : "
        f"{_format_float(point_errors.mean())}"
        if len(point_errors)
        else "Biais moyen : NA"
    )

    lines.append(
        "RMSE : "
        f"{_format_float("
            math.sqrt(
                squared_errors.mean()
            )
        )}"
        if len(squared_errors)
        else "RMSE : NA"
    )

    lines.append(
        ""
    )

    lines.append(
        "INTERPRÉTATION DE LA COUVERTURE"
    )
    lines.append(
        "-" * 72
    )

    lines.append(
        "La couverture inconditionnelle traite un IC "
        "indisponible comme non couvrant."
    )

    lines.append(
        "La couverture conditionnelle ne considère "
        "que les IC effectivement disponibles."
    )

    lines.append(
        "Ces deux quantités ne doivent pas être "
        "confondues."
    )

    lines.append(
        ""
    )

    lines.append(
        "CAS CONSTANT"
    )
    lines.append(
        "-" * 72
    )

    constant_dz = details.loc[
        (
            details["family"]
            == "constant"
        )
        & (
            details["metric"]
            == "cohen_dz"
        )
    ]

    if len(constant_dz):
        lines.append(
            "Cohen dz est traité comme indéfini "
            "pour la famille constant."
        )
        lines.append(
            "Le target_dz de ces scénarios est une "
            "étiquette de scénario, pas un estimand "
            "Cohen dz défini."
        )

    lines.append(
        ""
    )

    lines.append(
        "STABILITÉ"
    )
    lines.append(
        "-" * 72
    )

    if stability_summary is None:
        lines.append(
            "Audit de stabilité non exécuté."
        )
    elif stability_summary.empty:
        lines.append(
            "Audit de stabilité exécuté mais "
            "aucun résumé disponible."
        )
    else:
        max_within_point_sd = (
            stability_summary[
                "max_within_dataset_point_sd"
            ].dropna()
        )

        if len(
            max_within_point_sd
        ):
            lines.append(
                "Maximum de SD intra-jeu "
                "pour l'estimation ponctuelle : "
                f"{max_within_point_sd.max():.6g}"
            )

        mean_ci_width_sd = (
            stability_summary[
                "mean_ci_width_sd"
            ].dropna()
        )

        if len(
            mean_ci_width_sd
        ):
            lines.append(
                "Moyenne de la SD de largeur "
                "d'IC : "
                f"{mean_ci_width_sd.mean():.6g}"
            )

    lines.append(
        ""
    )

    lines.append(
        "AUDIT DES ERREURS"
    )
    lines.append(
        "-" * 72
    )

    error_table = (
        details.loc[
            details["status"]
            == "error",
            [
                "metric",
                "error_type",
                "error_message",
            ],
        ]
        .value_counts()
        .reset_index(
            name="count"
        )
    )

    if error_table.empty:
        lines.append(
            "Aucune exception V13.1 observée."
        )
    else:
        for _, row in error_table.iterrows():
            lines.append(
                f"{row['metric']} | "
                f"{row['error_type']} | "
                f"{row['count']} | "
                f"{row['error_message']}"
            )

    lines.append(
        ""
    )

    lines.append(
        "FIN DU RAPPORT"
    )

    return "\n".join(
        lines
    )


# ============================================================
# VALIDATION DES ARGUMENTS
# ============================================================

def validate_arguments(
    args: argparse.Namespace,
) -> None:
    if (
        args.n_simulations
        < 1
    ):
        raise ValueError(
            "n_simulations doit être >= 1."
        )

    if (
        args.n_bootstrap
        < MIN_AUDIT_BOOTSTRAP
    ):
        raise ValueError(
            "n_bootstrap doit être >= "
            f"{MIN_AUDIT_BOOTSTRAP}."
        )

    if (
        args.stability_datasets
        < 1
    ):
        raise ValueError(
            "stability_datasets doit être >= 1."
        )

    if (
        args.stability_bootstrap_seeds
        < 1
    ):
        raise ValueError(
            "stability_bootstrap_seeds doit être >= 1."
        )


# ============================================================
# PARSAGE DES ARGUMENTS
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit Monte Carlo de plasticity_v13_1.py."
        )
    )

    parser.add_argument(
        "--n-simulations",
        type=int,
        default=DEFAULT_N_SIMULATIONS,
        help=(
            "Nombre de simulations par scénario "
            "(défaut : 5000)."
        ),
    )

    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_N_BOOTSTRAP,
        help=(
            "Nombre de réplications bootstrap "
            "par appel V13.1 "
            "(défaut : 5000). "
            "V13.1 exige >= 1000."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            "Seed principal "
            f"(défaut : {DEFAULT_SEED})."
        ),
    )

    parser.add_argument(
        "--prefix",
        type=str,
        default="audit_monte_carlo_v13_1",
        help=(
            "Préfixe des fichiers de sortie."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help=(
            "Répertoire de sortie "
            "(défaut : répertoire courant)."
        ),
    )

    parser.add_argument(
        "--no-stability",
        action="store_true",
        help=(
            "Désactive l'audit de stabilité."
        ),
    )

    parser.add_argument(
        "--stability-datasets",
        type=int,
        default=(
            DEFAULT_N_STABILITY_DATASETS
        ),
        help=(
            "Nombre de jeux de données fixes "
            "par scénario pour la stabilité."
        ),
    )

    parser.add_argument(
        "--stability-bootstrap-seeds",
        type=int,
        default=(
            DEFAULT_N_STABILITY_BOOTSTRAP_SEEDS
        ),
        help=(
            "Nombre de seeds bootstrap par "
            "jeu fixe pour la stabilité."
        ),
    )

    parser.add_argument(
        "--force-large",
        action="store_true",
        help=(
            "Autorise l'exécution au-delà de "
            "la limite de sécurité de charge."
        ),
    )

    parser.add_argument(
        "--no-details",
        action="store_true",
        help=(
            "N'écrit pas le CSV détaillé Monte Carlo."
        ),
    )

    return parser


# ============================================================
# EXÉCUTION MONTE CARLO
# ============================================================

def run_monte_carlo(
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    total_simulations = (
        count_scenarios()
        * args.n_simulations
    )

    completed = 0

    for (
        scenario_index,
        family,
        n,
        target_dz,
        missingness,
    ) in iter_scenarios():

        print(
            ""
        )

        print(
            "Scénario "
            f"{scenario_index + 1}/"
            f"{count_scenarios()} : "
            f"family={family}, "
            f"n={n}, "
            f"target_dz={target_dz}, "
            f"missingness={missingness}",
            flush=True,
        )

        for simulation_index in range(
            args.n_simulations
        ):
            simulation_rows = (
                run_one_simulation(
                    family=family,
                    n=n,
                    target_dz=target_dz,
                    missingness=missingness,
                    simulation_index=(
                        (
                            scenario_index
                            * args.n_simulations
                        )
                        + simulation_index
                    ),
                    base_seed=args.seed,
                    n_bootstrap=(
                        args.n_bootstrap
                    ),
                )
            )

            rows.extend(
                simulation_rows
            )

            completed += 1

            if (
                completed % max(
                    1,
                    args.n_simulations
                    // 10,
                )
                == 0
                or completed
                == total_simulations
            ):
                print(
                    f"  progression : "
                    f"{completed}/"
                    f"{total_simulations}",
                    flush=True,
                )

    return pd.DataFrame(
        rows
    )


# ============================================================
# ÉCRITURE DES SORTIES
# ============================================================

def write_outputs(
    output_dir: Path,
    prefix: str,
    details: pd.DataFrame,
    summary: pd.DataFrame,
    stability_details: Optional[pd.DataFrame],
    stability_dataset_summary: Optional[pd.DataFrame],
    stability_summary: Optional[pd.DataFrame],
    report: str,
    write_details: bool,
) -> None:
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if write_details:
        details_path = (
            output_dir
            / f"{prefix}_details.csv"
        )

        details.to_csv(
            details_path,
            index=False,
        )

    summary_path = (
        output_dir
        / f"{prefix}_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    if (
        stability_details
        is not None
    ):
        (
            output_dir
            / f"{prefix}_stability_details.csv"
        ).to_csv(
            stability_details,
            index=False,
        )

    if (
        stability_dataset_summary
        is not None
    ):
        (
            output_dir
            / f"{prefix}_stability_dataset_summary.csv"
        ).to_csv(
            stability_dataset_summary,
            index=False,
        )

    if (
        stability_summary
        is not None
    ):
        (
            output_dir
            / f"{prefix}_stability_summary.csv"
        ).to_csv(
            stability_summary,
            index=False,
        )

    report_path = (
        output_dir
        / f"{prefix}_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )


# ============================================================
# CORRECTION DU WRITE STABILITY
# ============================================================

def write_stability_outputs(
    output_dir: Path,
    prefix: str,
    stability_details: pd.DataFrame,
    stability_dataset_summary: pd.DataFrame,
    stability_summary: pd.DataFrame,
) -> None:
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    stability_details.to_csv(
        output_dir
        / f"{prefix}_stability_details.csv",
        index=False,
    )

    stability_dataset_summary.to_csv(
        output_dir
        / f"{prefix}_stability_dataset_summary.csv",
        index=False,
    )

    stability_summary.to_csv(
        output_dir
        / f"{prefix}_stability_summary.csv",
        index=False,
    )


# ============================================================
# MAIN
# ============================================================

def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        validate_arguments(
            args
        )

        validate_v13_environment()

        output_dir = Path(
            args.output_dir
        )

        stability_enabled = (
            not args.no_stability
        )

        workload = estimate_workload(
            n_simulations=(
                args.n_simulations
            ),
            n_bootstrap=(
                args.n_bootstrap
            ),
            stability=(
                stability_enabled
            ),
            n_stability_datasets=(
                args.stability_datasets
            ),
            n_stability_bootstrap_seeds=(
                args.stability_bootstrap_seeds
            ),
        )

        print_workload(
            workload
        )

        if (
            workload[
                "total_bootstrap_resamples"
            ]
            > MAX_ESTIMATED_BOOTSTRAP_RESAMPLES
            and not args.force_large
        ):
            print(
                "",
                file=sys.stderr,
            )

            print(
                "Exécution refusée par la "
                "limite de sécurité de charge.",
                file=sys.stderr,
            )

            print(
                "Cette configuration représente "
                f"{workload['total_bootstrap_resamples']:,} "
                "rééchantillonnages bootstrap.",
                file=sys.stderr,
            )

            print(
                "Utiliser --force-large pour "
                "autoriser explicitement cette charge.",
                file=sys.stderr,
            )

            return 2

        print(
            ""
        )

        print(
            "Début de l'audit Monte Carlo...",
            flush=True,
        )

        details = run_monte_carlo(
            args
        )

        summary = summarize_details(
            details
        )

        stability_details = None
        stability_dataset_summary = None
        stability_summary = None

        if stability_enabled:
            print(
                ""
            )

            print(
                "=" * 72
            )

            print(
                "DÉBUT DE L'AUDIT DE STABILITÉ"
            )

            print(
                "=" * 72,
                flush=True,
            )

            (
                stability_details,
                stability_dataset_summary,
                stability_summary,
            ) = run_stability_audit(
                base_seed=args.seed,
                n_bootstrap=(
                    args.n_bootstrap
                ),
                n_datasets=(
                    args.stability_datasets
                ),
                n_bootstrap_seeds=(
                    args.stability_bootstrap_seeds
                ),
            )

        report = build_global_report(
            details=details,
            summary=summary,
            stability_summary=(
                stability_summary
            ),
            workload=workload,
            args=args,
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not args.no_details:
            details.to_csv(
                output_dir
                / (
                    f"{args.prefix}"
                    "_details.csv"
                ),
                index=False,
            )

        summary.to_csv(
            output_dir
            / (
                f"{args.prefix}"
                "_summary.csv"
            ),
            index=False,
        )

        if (
            stability_details
            is not None
        ):
            write_stability_outputs(
                output_dir=(
                    output_dir
                ),
                prefix=args.prefix,
                stability_details=(
                    stability_details
                ),
                stability_dataset_summary=(
                    stability_dataset_summary
                ),
                stability_summary=(
                    stability_summary
                ),
            )

        report_path = (
            output_dir
            / (
                f"{args.prefix}"
                "_report.txt"
            )
        )

        report_path.write_text(
            report,
            encoding="utf-8",
        )

        print(
            ""
        )

        print(
            "=" * 72
        )

        print(
            "AUDIT TERMINÉ"
        )

        print(
            "=" * 72
        )

        print(
            f"Répertoire : "
            f"{output_dir.resolve()}"
        )

        if not args.no_details:
            print(
                "Détails : "
                f"{args.prefix}_details.csv"
            )

        print(
            "Résumé : "
            f"{args.prefix}_summary.csv"
        )

        if stability_enabled:
            print(
                "Stabilité : "
                f"{args.prefix}_stability_details.csv"
            )

            print(
                "Résumé stabilité dataset : "
                f"{args.prefix}"
                "_stability_dataset_summary.csv"
            )

            print(
                "Résumé stabilité : "
                f"{args.prefix}"
                "_stability_summary.csv"
            )

        print(
            "Rapport : "
            f"{args.prefix}_report.txt"
        )

        print(
            ""
        )

        print(
            report
        )

        return 0

    except KeyboardInterrupt:
        print(
            "\nAudit interrompu par l'utilisateur.",
            file=sys.stderr,
        )
        return 130

    except Exception as exc:
        print(
            "",
            file=sys.stderr,
        )

        print(
            "ERREUR FATALE DANS L'AUDIT",
            file=sys.stderr,
        )

        print(
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        print(
            "",
            file=sys.stderr,
        )

        traceback.print_exc()

        return 1


if __name__ == "__main__":
    raise SystemExit(
        main()
                )
