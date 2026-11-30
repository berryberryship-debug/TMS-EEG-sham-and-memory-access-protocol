# audit_monte_carlo2.py
#
# ==============================================================================
# AUDIT MONTE CARLO INDUSTRIEL DE LA VALIDATION STATISTIQUE V13.1
# ==============================================================================
#
# Version du protocole : V13.1-MC-AUDIT-INDUSTRIAL-SUITE (rév. 9)
# Référence normative  : plasticity_v13_1.__version__ == "13.1"
#
# CORRECTIONS INTÉGRÉES DANS CETTE RÉVISION :
# (A) Configuration par défaut exécutable sans blocage sous le plafond de
#     sécurité (MAX_ESTIMATED_BOOTSTRAP_RESAMPLES = 100 000 000), tout en
#     conservant les constantes de référence pour la campagne industrielle
#     complète (--force-large).
# (B) Distinction explicite en volumétrie réelle entre :
#     1. réplications bootstrap demandées lors des appels lancés ;
#     2. réplications demandées confirmées par les retours V13.1 reçus ;
#     3. réplications bootstrap valides rapportées par V13.1 (n_bootstrap_valid).
# (C) Validation sémantique complète du contrat V13.1 dans
#     validate_v13_result_schema() : effect_metric, effect_threshold,
#     expected_direction, effect_value, ci_available, bornes d'IC, ci_method,
#     ci_unavailable_reason, n_bootstrap_requested (cohérent avec l'appel),
#     n_bootstrap_valid, bootstrap_minimum_required, bootstrap_valid_rate et
#     valide.
# (D) Verdict final stratifié par métrique (raw_mean_difference et cohen_dz)
#     pour la disponibilité des IC et des résultats nominaux, en Monte Carlo
#     comme en stabilité conditionnelle.
# (E) Séparation stricte EXECUTION_ERROR / INVALID_CONTRACT, seuil unifié à
#     deux paires complètes, classification NOT_ESTIMABLE pour SD(diff) == 0,
#     et enregistrement explicite de validate_manipulation_called.
# ==============================================================================

from __future__ import annotations

import argparse
import dataclasses
import enum
import math
import sys
import time
from pathlib import Path
from typing import (
    Any,
    Dict,
    Final,
    FrozenSet,
    Generator,
    List,
    Mapping,
    Optional,
    Tuple,
)

import numpy as np
import pandas as pd

try:
    import plasticity_v13_1 as v13
except ImportError as exc:
    sys.stderr.write(
        "\n[FATAL ERROR] Impossible de charger plasticity_v13_1.py.\n"
        "Ce module doit impérativement être présent dans le PYTHONPATH "
        "ou dans le même répertoire que le présent audit.\n\n"
    )
    raise SystemExit(1) from exc


# ==============================================================================
# CONFIGURATION ET CONSTANTES DU PROTOCOLE
# ==============================================================================

PROTOCOL_VERSION: Final[str] = "V13.1-MC-AUDIT-INDUSTRIAL-SUITE"
EXPECTED_V13_VERSION: Final[str] = "13.1"

FAMILIES: Final[Tuple[str, ...]] = (
    "normal",
    "skewed",
    "heavy_tail",
    "outlier",
    "low_variance",
    "constant",
)

SAMPLE_SIZES: Final[Tuple[int, ...]] = (2, 3, 5, 10, 20, 50)

TARGET_DZ: Final[Tuple[float, ...]] = (0.0, 0.2, 0.5, 0.8)

MISSINGNESS_LEVELS: Final[Tuple[float, ...]] = (0.0, 0.10)

EFFECT_METRICS: Final[Tuple[str, ...]] = (
    "raw_mean_difference",
    "cohen_dz",
)

MIN_EFFECT_BY_METRIC: Final[Mapping[str, float]] = {
    "raw_mean_difference": 0.3,
    "cohen_dz": 0.5,
}

# Seuil opérationnel de paires complètes imposé par V13.1.
MIN_COMPLETE_PAIRS_BY_METRIC: Final[Mapping[str, int]] = {
    "raw_mean_difference": 2,
    "cohen_dz": 2,
}

EXPECTED_DIRECTION: Final[str] = "control_gt_perturbed"
CI_LEVEL: Final[float] = 0.95
NAN_POLICY: Final[str] = "omit_trials"
MIN_VALID_PER_CONDITION: Final[int] = 1

# Paramètres par défaut exécutables sous le plafond de sécurité (86 400 000 <= 100 000 000).
DEFAULT_N_SIMULATIONS: Final[int] = 100
DEFAULT_N_BOOTSTRAP: Final[int] = 1000
DEFAULT_SEED: Final[int] = 20261128

DEFAULT_N_STABILITY_DATASETS: Final[int] = 2
DEFAULT_N_STABILITY_BOOTSTRAP_SEEDS: Final[int] = 25

# Paramètres de référence pour une campagne industrielle complète (exige --force-large).
INDUSTRIAL_N_SIMULATIONS: Final[int] = 5000
INDUSTRIAL_N_BOOTSTRAP: Final[int] = 5000
INDUSTRIAL_N_STABILITY_DATASETS: Final[int] = 5
INDUSTRIAL_N_STABILITY_BOOTSTRAP_SEEDS: Final[int] = 100

MIN_AUDIT_BOOTSTRAP: Final[int] = 1000
MAX_ESTIMATED_BOOTSTRAP_RESAMPLES: Final[int] = 100_000_000

FILE_ENCODING: Final[str] = "utf-8"
CSV_FLOAT_FORMAT: Final[str] = "%.10f"


# ==============================================================================
# TAXONOMIE FORMELLE DES ÉTATS ET CONTRAT D'INTERFACE V13.1
# ==============================================================================

class SimulationStatus(str, enum.Enum):
    """Statuts mutuellement exclusifs d'une cellule de simulation."""
    OK = "ok"
    INSUFFICIENT_DATA = "insufficient_data"
    NOT_ESTIMABLE = "not_estimable"
    EXECUTION_ERROR = "error"
    INVALID_CONTRACT = "contract_violation"


class DistributionFamily(str, enum.Enum):
    NORMAL = "normal"
    SKEWED = "skewed"
    HEAVY_TAIL = "heavy_tail"
    OUTLIER = "outlier"
    LOW_VARIANCE = "low_variance"
    CONSTANT = "constant"


class MetricName(str, enum.Enum):
    RAW_MEAN_DIFFERENCE = "raw_mean_difference"
    COHEN_DZ = "cohen_dz"


class V13ContractViolation(RuntimeError):
    """Levée lorsque la sortie de V13.1 viole le contrat formel attendu."""
    pass


REQUIRED_RESULT_KEYS: Final[FrozenSet[str]] = frozenset({
    "n_complete_participants",
    "n_excluded_for_nan_policy",
    "n_participants_with_nan",
    "difference_moyenne_control_minus_perturbed",
    "cohen_dz",
    "effect_value",
    "effect_metric",
    "effect_threshold",
    "expected_direction",
    "ci_available",
    "ci_low",
    "ci_high",
    "ci_unavailable_reason",
    "ci_method",
    "n_bootstrap_requested",
    "n_bootstrap_valid",
    "bootstrap_valid_rate",
    "bootstrap_minimum_required",
    "valide",
})


# ==============================================================================
# STRUCTURES DE DONNÉES TYPÉES
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class ScenarioParameters:
    scenario_index: int
    family: str
    n: int
    target_dz: float
    missingness: float

    @property
    def identifier(self) -> str:
        return (
            f"sc_{self.scenario_index:03d}__fam_{self.family}__"
            f"n_{self.n:02d}__dz_{self.target_dz:.2f}__miss_{self.missingness:.2f}"
        )


@dataclasses.dataclass(frozen=True)
class SimulationResultRow:
    protocol_version: str
    v13_version: str
    family: str
    n: int
    target_dz: float
    missingness: float
    simulation: int
    metric: str
    true_effect: float
    estimand_defined: bool
    min_effect: float
    expected_direction: str
    n_bootstrap_requested_audit: int
    bootstrap_seed: int
    validate_manipulation_called: bool
    status: str
    error_type: Optional[str]
    error_message: Optional[str]
    n_complete_participants: float
    n_excluded_for_nan_policy: float
    n_participants_with_nan: float
    point_estimate: float
    ci_low: float
    ci_high: float
    ci_available: bool
    ci_width: float
    n_bootstrap_requested_v13: float
    n_bootstrap_valid: float
    bootstrap_valid_rate: float
    validated: Optional[bool]
    coverage: Optional[bool]
    point_error: float
    squared_error: float

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class StabilityDetailRow:
    scenario_index: int
    family: str
    n: int
    target_dz: float
    missingness: float
    dataset_index: int
    dataset_seed: int
    metric: str
    bootstrap_index: int
    bootstrap_seed: int
    n_bootstrap_requested_audit: int
    true_effect: float
    estimand_defined: bool
    validate_manipulation_called: bool
    status: str
    point_estimate: float
    ci_low: float
    ci_high: float
    ci_width: float
    ci_available: bool
    coverage: Optional[bool]
    n_bootstrap_requested_v13: float
    n_bootstrap_valid: float
    bootstrap_valid_rate: float
    validated: Optional[bool]
    error_type: Optional[str]
    error_message: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


# ==============================================================================
# UTILITAIRES DE SÉCURITÉ NUMÉRIQUE ET FORMATAGE
# ==============================================================================

def safe_is_nan(value: Any) -> bool:
    if value is None:
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError, AttributeError):
        return False


def safe_float(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        res = float(value)
        return res if math.isfinite(res) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def safe_bool(value: Any) -> Optional[bool]:
    if value is None or safe_is_nan(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.number)):
        if math.isnan(float(value)):
            return None
        return bool(value != 0)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes", "oui"}:
            return True
        if low in {"false", "0", "no", "non"}:
            return False
    return None


def format_iso_ca_float(value: Any, digits: int = 6) -> str:
    f = safe_float(value)
    if not math.isfinite(f):
        return "NA"
    return f"{f:.{digits}f}"


def format_iso_ca_pct(value: Any, digits: int = 2) -> str:
    f = safe_float(value)
    if not math.isfinite(f):
        return "NA"
    return f"{100.0 * f:.{digits}f} %"


def format_iso_ca_int(value: Any) -> str:
    try:
        iv = int(value)
        return f"{iv:,}".replace(",", " ")
    except (TypeError, ValueError):
        return "NA"


def generate_deterministic_seed(base_seed: int, *entropy_components: int) -> int:
    state = int(base_seed) & 0xFFFFFFFF
    for component in entropy_components:
        state = (
            state * 1664525
            + (int(component) & 0xFFFFFFFF) * 1013904223
            + 374761393
        ) & 0xFFFFFFFF
    return int(state)


def get_metric_threshold(metric: str) -> float:
    if metric not in MIN_EFFECT_BY_METRIC:
        raise ValueError(
            f"Métrique inconnue ou non répertoriée dans le protocole : {metric!r}. "
            f"Métriques supportées : {list(MIN_EFFECT_BY_METRIC.keys())}"
        )
    return float(MIN_EFFECT_BY_METRIC[metric])


def get_min_complete_pairs(metric: str) -> int:
    """Renvoie le seuil de paires imposé par V13.1."""
    if metric not in MIN_COMPLETE_PAIRS_BY_METRIC:
        raise ValueError(
            f"Métrique non répertoriée dans MIN_COMPLETE_PAIRS_BY_METRIC : {metric!r}."
        )
    return int(MIN_COMPLETE_PAIRS_BY_METRIC[metric])


# ==============================================================================
# AUDIT STATIQUE DE L'ENVIRONNEMENT RUNTIME V13.1
# ==============================================================================

def validate_v13_runtime_environment() -> None:
    observed_version = getattr(v13, "__version__", None)
    if observed_version != EXPECTED_V13_VERSION:
        raise RuntimeError(
            f"[ENV_ERROR] Version incompatible de plasticity_v13_1 : {observed_version!r}. "
            f"La version strictement exigée par cet audit est {EXPECTED_V13_VERSION!r}."
        )

    required_callables = ("prepare_paired_data", "validate_manipulation")
    missing_callables = [
        name for name in required_callables if not callable(getattr(v13, name, None))
    ]
    if missing_callables:
        raise RuntimeError(
            f"[ENV_ERROR] L'API V13.1 est défectueuse. "
            f"Fonctions requises manquantes ou non exécutables : {missing_callables}"
        )


def validate_v13_result_schema(
    result: Mapping[str, Any],
    expected_metric: Optional[str] = None,
    estimand_defined: Optional[bool] = None,
    expected_threshold: Optional[float] = None,
    expected_direction: Optional[str] = None,
    expected_n_bootstrap: Optional[int] = None,
) -> None:
    """
    Validation structurelle ET sémantique du dictionnaire retourné par
    validate_manipulation().
    """
    if not isinstance(result, (dict, Mapping)):
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] validate_manipulation() doit retourner une instance "
            f"de Mapping. Type reçu : {type(result).__name__}"
        )

    observed_keys = set(result.keys())
    missing_keys = REQUIRED_RESULT_KEYS - observed_keys
    if missing_keys:
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] Sortie V13.1 incomplète par rapport au contrat formel. "
            f"Clés obligatoires manquantes : {sorted(missing_keys)}"
        )

    numeric_types = (int, float, np.integer, np.floating)

    # 1. Cohérence effect_metric, effect_threshold et expected_direction
    if expected_metric is not None:
        reported_metric = result.get("effect_metric")
        if reported_metric != expected_metric:
            raise V13ContractViolation(
                f"[SCHEMA_ERROR] effect_metric incohérent : attendu "
                f"{expected_metric!r}, reçu {reported_metric!r}."
            )

    raw_threshold = result.get("effect_threshold")
    if isinstance(raw_threshold, (bool, np.bool_)) or not isinstance(
        raw_threshold, numeric_types
    ):
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] effect_threshold doit être numérique : "
            f"{raw_threshold!r} ({type(raw_threshold).__name__})."
        )
    reported_threshold = float(raw_threshold)
    if not math.isfinite(reported_threshold):
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] effect_threshold doit être fini : {reported_threshold!r}."
        )
    if expected_threshold is not None and abs(reported_threshold - float(expected_threshold)) > 1e-12:
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] effect_threshold incohérent avec l'appel : attendu "
            f"{float(expected_threshold)!r}, reçu {reported_threshold!r}."
        )

    raw_direction = result.get("expected_direction")
    if not isinstance(raw_direction, str) or not raw_direction.strip():
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] expected_direction doit être une chaîne non vide : "
            f"{raw_direction!r}."
        )
    if expected_direction is not None and raw_direction != expected_direction:
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] expected_direction incohérent avec l'appel : attendu "
            f"{expected_direction!r}, reçu {raw_direction!r}."
        )

    # 2. Validation conditionnelle de effect_value
    raw_effect = result.get("effect_value")
    if isinstance(raw_effect, (bool, np.bool_)):
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] effect_value ne peut pas être booléen : "
            f"{raw_effect!r} ({type(raw_effect).__name__})."
        )

    if raw_effect is None:
        effect_value = float("nan")
    elif isinstance(raw_effect, numeric_types):
        effect_value = float(raw_effect)
    else:
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] effect_value non numérique : "
            f"{raw_effect!r} ({type(raw_effect).__name__})."
        )

    if estimand_defined is True and not math.isfinite(effect_value):
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] effect_value non fini alors que l'estimand est défini : "
            f"{effect_value!r}."
        )

    # 3. ci_available strictement booléen, ci_method et ci_unavailable_reason
    raw_ci_avail = result.get("ci_available")
    if not isinstance(raw_ci_avail, (bool, np.bool_)):
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] ci_available doit être strictement booléen : reçu "
            f"{raw_ci_avail!r} ({type(raw_ci_avail).__name__})."
        )
    ci_available = bool(raw_ci_avail)

    raw_ci_method = result.get("ci_method")
    if not isinstance(raw_ci_method, str) or not raw_ci_method.strip():
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] ci_method doit être une chaîne non vide : "
            f"{raw_ci_method!r}."
        )

    raw_unavail_reason = result.get("ci_unavailable_reason")
    if ci_available:
        if raw_unavail_reason is not None and (
            not isinstance(raw_unavail_reason, str) or raw_unavail_reason.strip() != ""
        ):
            raise V13ContractViolation(
                f"[SCHEMA_ERROR] ci_unavailable_reason doit être None ou vide lorsque "
                f"ci_available=True : reçu {raw_unavail_reason!r}."
            )
    else:
        if not isinstance(raw_unavail_reason, str) or not raw_unavail_reason.strip():
            raise V13ContractViolation(
                f"[SCHEMA_ERROR] ci_unavailable_reason doit expliquer l'absence d'IC "
                f"lorsque ci_available=False : reçu {raw_unavail_reason!r}."
            )

    # 4. Cohérence des bornes lorsque le CI est déclaré disponible
    if ci_available:
        ci_low_raw = result.get("ci_low")
        ci_high_raw = result.get("ci_high")
        if isinstance(ci_low_raw, (bool, np.bool_)) or isinstance(
            ci_high_raw, (bool, np.bool_)
        ):
            raise V13ContractViolation(
                "[SCHEMA_ERROR] Les bornes IC doivent être numériques, pas booléennes."
            )
        try:
            low = float(ci_low_raw)
            high = float(ci_high_raw)
        except (TypeError, ValueError):
            raise V13ContractViolation(
                "[SCHEMA_ERROR] ci_available=True mais ci_low/ci_high non numériques."
            )
        if not (math.isfinite(low) and math.isfinite(high)):
            raise V13ContractViolation(
                f"[SCHEMA_ERROR] ci_available=True mais bornes non finies : "
                f"low={low!r}, high={high!r}."
            )
        if low > high:
            raise V13ContractViolation(
                f"[SCHEMA_ERROR] Bornes d'IC incohérentes : "
                f"ci_low={low!r} > ci_high={high!r}."
            )
        if not math.isfinite(effect_value):
            raise V13ContractViolation(
                f"[SCHEMA_ERROR] ci_available=True mais effect_value non fini : "
                f"{effect_value!r}."
            )

    # 5. Cohérence stricte des compteurs bootstrap et du minimum requis
    raw_req = result.get("n_bootstrap_requested")
    raw_val = result.get("n_bootstrap_valid")
    raw_min_req = result.get("bootstrap_minimum_required")

    if isinstance(raw_req, (bool, np.bool_)):
        raise V13ContractViolation(
            "[SCHEMA_ERROR] n_bootstrap_requested ne peut pas être booléen."
        )

    if isinstance(raw_val, (bool, np.bool_)):
        raise V13ContractViolation(
            "[SCHEMA_ERROR] n_bootstrap_valid ne peut pas être booléen."
        )

    if isinstance(raw_min_req, (bool, np.bool_)):
        raise V13ContractViolation(
            "[SCHEMA_ERROR] bootstrap_minimum_required ne peut pas être booléen."
        )

    if not isinstance(raw_req, numeric_types):
        raise V13ContractViolation(
            "[SCHEMA_ERROR] n_bootstrap_requested doit être numérique : "
            f"{raw_req!r}."
        )

    if not isinstance(raw_val, numeric_types):
        raise V13ContractViolation(
            "[SCHEMA_ERROR] n_bootstrap_valid doit être numérique : "
            f"{raw_val!r}."
        )

    if not isinstance(raw_min_req, numeric_types):
        raise V13ContractViolation(
            "[SCHEMA_ERROR] bootstrap_minimum_required doit être numérique : "
            f"{raw_min_req!r}."
        )

    n_req = float(raw_req)
    n_val = float(raw_val)
    n_min_req = float(raw_min_req)

    if not math.isfinite(n_req):
        raise V13ContractViolation(
            "[SCHEMA_ERROR] n_bootstrap_requested doit être fini : "
            f"{n_req!r}."
        )

    if not math.isfinite(n_val):
        raise V13ContractViolation(
            "[SCHEMA_ERROR] n_bootstrap_valid doit être fini : "
            f"{n_val!r}."
        )

    if not math.isfinite(n_min_req):
        raise V13ContractViolation(
            "[SCHEMA_ERROR] bootstrap_minimum_required doit être fini : "
            f"{n_min_req!r}."
        )

    if n_req < 0.0 or not n_req.is_integer():
        raise V13ContractViolation(
            "[SCHEMA_ERROR] n_bootstrap_requested doit être un entier "
            f"positif ou nul : {n_req!r}."
        )

    if expected_n_bootstrap is not None and int(round(n_req)) != int(expected_n_bootstrap):
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] n_bootstrap_requested incohérent avec l'appel : attendu "
            f"{int(expected_n_bootstrap)}, reçu {int(round(n_req))}."
        )

    if n_val < 0.0 or not n_val.is_integer():
        raise V13ContractViolation(
            "[SCHEMA_ERROR] n_bootstrap_valid doit être un entier "
            f"positif ou nul : {n_val!r}."
        )

    if n_min_req < 0.0 or not n_min_req.is_integer():
        raise V13ContractViolation(
            "[SCHEMA_ERROR] bootstrap_minimum_required doit être un entier "
            f"positif ou nul : {n_min_req!r}."
        )

    if n_val > n_req:
        raise V13ContractViolation(
            "[SCHEMA_ERROR] n_bootstrap_valid "
            f"({n_val!r}) > n_bootstrap_requested ({n_req!r})."
        )

    if ci_available and n_val < n_min_req:
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] ci_available=True alors que n_bootstrap_valid "
            f"({n_val!r}) < bootstrap_minimum_required ({n_min_req!r})."
        )

    # 6. Cohérence de bootstrap_valid_rate et type de valide
    raw_rate = result.get("bootstrap_valid_rate")
    if isinstance(raw_rate, (bool, np.bool_)) or not isinstance(raw_rate, numeric_types):
        raise V13ContractViolation(
            "[SCHEMA_ERROR] bootstrap_valid_rate doit être numérique : "
            f"{raw_rate!r} ({type(raw_rate).__name__})."
        )
    rate_val = float(raw_rate)
    if not math.isfinite(rate_val) or not (0.0 <= rate_val <= 1.0):
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] bootstrap_valid_rate hors bornes [0, 1] : {rate_val!r}."
        )
    if n_req > 0.0:
        expected_rate = n_val / n_req
        if abs(rate_val - expected_rate) > 1e-9:
            raise V13ContractViolation(
                f"[SCHEMA_ERROR] bootstrap_valid_rate ({rate_val!r}) incohérent avec "
                f"n_bootstrap_valid / n_bootstrap_requested ({expected_rate!r})."
            )
    elif rate_val != 0.0:
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] bootstrap_valid_rate ({rate_val!r}) doit valoir 0.0 "
            "lorsque n_bootstrap_requested == 0."
        )

    raw_valid_flag = result.get("valide")
    if not isinstance(raw_valid_flag, (bool, np.bool_)):
        raise V13ContractViolation(
            f"[SCHEMA_ERROR] valide doit être strictement booléen : reçu "
            f"{raw_valid_flag!r} ({type(raw_valid_flag).__name__})."
        )


# ==============================================================================
# GÉNÉRATION DES DIFFÉRENCES VRAIES
# ==============================================================================

def generate_ground_truth_differences(
    family: str,
    n: int,
    target_dz: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, Optional[float]]:
    if family not in FAMILIES:
        raise ValueError(f"Famille distributionnelle inconnue : {family!r}")
    if n < 2:
        raise ValueError(f"La taille d'échantillon nominale doit être n >= 2. Reçu : {n}")

    if family == "normal":
        true_sd = 1.0
        centered_noise = rng.normal(loc=0.0, scale=true_sd, size=n)
        differences = centered_noise + (target_dz * true_sd)
        true_raw_effect = float(target_dz * true_sd)
        true_dz: Optional[float] = float(target_dz)

    elif family == "skewed":
        true_sd = 1.0
        centered_noise = rng.exponential(scale=1.0, size=n) - 1.0
        differences = centered_noise + (target_dz * true_sd)
        true_raw_effect = float(target_dz * true_sd)
        true_dz = float(target_dz)

    elif family == "heavy_tail":
        true_sd = 1.0
        raw_t = rng.standard_t(df=3, size=n)
        centered_noise = raw_t / math.sqrt(3.0)
        differences = centered_noise + (target_dz * true_sd)
        true_raw_effect = float(target_dz * true_sd)
        true_dz = float(target_dz)

    elif family == "outlier":
        p_outlier = 0.02
        outlier_amplitude = 5.0
        base_variance = 0.5
        base_sd = math.sqrt(base_variance)
        is_outlier = rng.random(size=n) < p_outlier
        centered_noise = rng.normal(loc=0.0, scale=base_sd, size=n)
        signs = rng.choice(np.array([-1.0, 1.0]), size=n)
        centered_noise[is_outlier] = signs[is_outlier] * outlier_amplitude
        theoretical_variance = ((1.0 - p_outlier) * base_variance) + (p_outlier * (outlier_amplitude ** 2))
        true_sd = math.sqrt(theoretical_variance)
        differences = centered_noise + (target_dz * true_sd)
        true_raw_effect = float(target_dz * true_sd)
        true_dz = float(target_dz)

    elif family == "low_variance":
        true_sd = 1e-6
        centered_noise = rng.normal(loc=0.0, scale=true_sd, size=n)
        differences = centered_noise + (target_dz * true_sd)
        true_raw_effect = float(target_dz * true_sd)
        true_dz = float(target_dz)

    elif family == "constant":
        differences = np.full(n, fill_value=float(target_dz), dtype=float)
        true_raw_effect = float(target_dz)
        true_dz = None

    else:
        raise AssertionError(f"Branche distributionnelle non implémentée : {family}")

    differences_array = np.asarray(differences, dtype=np.float64)
    if differences_array.shape != (n,):
        raise RuntimeError(
            f"Incohérence de forme dimensionnelle : attendu ({n},), reçu {differences_array.shape}"
        )
    if not np.isfinite(differences_array).all():
        raise RuntimeError(
            f"Génération d'observations non finies dans la famille {family}."
        )
    return differences_array, true_raw_effect, true_dz


# ==============================================================================
# CONSTRUCTION DU DATAFRAME LONG APPARIÉ ET INJECTION MCAR
# ==============================================================================

def construct_paired_long_dataframe(
    differences: np.ndarray,
    missingness: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    differences = np.asarray(differences, dtype=np.float64)
    n = len(differences)
    participants = np.arange(1, n + 1, dtype=np.int64)

    df_control = pd.DataFrame({
        "participant": participants,
        "plasticity": "plasticity_control",
        "plasticity_index": differences,
    })
    df_perturbed = pd.DataFrame({
        "participant": participants,
        "plasticity": "plasticity_perturbed",
        "plasticity_index": np.zeros(n, dtype=np.float64),
    })
    df_combined = pd.concat([df_control, df_perturbed], ignore_index=True)

    if missingness > 0.0:
        mask = rng.random(size=len(df_combined)) < missingness
        df_combined.loc[mask, "plasticity_index"] = np.nan

    return df_combined


# ==============================================================================
# PRÉPARATION DES DONNÉES V13.1
# ==============================================================================

def execute_v13_data_preparation_step(
    df: pd.DataFrame,
) -> Tuple[str, Optional[str], Optional[str], Optional[pd.DataFrame], Dict[str, Any]]:
    """
    Statut de retour : "ok" | "error" | "contract_violation".
    Les malformations structurelles de prepare_paired_data() et les
    violations de contrat V13.1 sont classées "contract_violation" et non "error".
    """
    try:
        raw_prep_output = v13.prepare_paired_data(
            df=df,
            plasticity_col="plasticity_index",
            group_col="plasticity",
            participant_col="participant",
            nan_policy=NAN_POLICY,
            min_valid_per_condition=MIN_VALID_PER_CONDITION,
        )

        if not isinstance(raw_prep_output, tuple) or len(raw_prep_output) != 2:
            return (
                "contract_violation",
                "ContractViolation_PreparePairedDataReturnType",
                (
                    f"prepare_paired_data() doit retourner un tuple (DataFrame, dict), "
                    f"obtenu : {type(raw_prep_output).__name__}"
                ),
                None,
                {},
            )

        paired_df, missing_report = raw_prep_output

        if not isinstance(paired_df, pd.DataFrame):
            return (
                "contract_violation",
                "ContractViolation_PairedDataFrameType",
                (
                    f"Le premier élément du tuple doit être un pd.DataFrame, "
                    f"obtenu : {type(paired_df).__name__}"
                ),
                None,
                {},
            )

        if not isinstance(missing_report, (dict, Mapping)):
            return (
                "contract_violation",
                "ContractViolation_MissingReportType",
                (
                    f"Le second élément du tuple doit être un Mapping/dict, "
                    f"obtenu : {type(missing_report).__name__}"
                ),
                paired_df,
                {},
            )

        return ("ok", None, None, paired_df, dict(missing_report))

    except V13ContractViolation as exc:
        return (
            "contract_violation",
            type(exc).__name__,
            str(exc),
            None,
            {},
        )

    except Exception as exc:
        return ("error", type(exc).__name__, str(exc), None, {})


# ==============================================================================
# EXÉCUTION UNITAIRE DE SIMULATION
# ==============================================================================

def run_single_simulation_cell(
    family: str,
    n: int,
    target_dz: float,
    missingness: float,
    simulation_index: int,
    base_seed: int,
    n_bootstrap: int,
) -> List[SimulationResultRow]:
    data_generation_seed = generate_deterministic_seed(base_seed, simulation_index, 17)
    rng_data = np.random.default_rng(data_generation_seed)

    differences, true_raw_effect, true_dz = generate_ground_truth_differences(
        family=family, n=n, target_dz=target_dz, rng=rng_data,
    )

    missing_mask_seed = generate_deterministic_seed(base_seed, simulation_index, 31)
    rng_missing = np.random.default_rng(missing_mask_seed)

    df_raw = construct_paired_long_dataframe(
        differences=differences, missingness=missingness, rng=rng_missing,
    )

    (
        prep_status,
        prep_err_type,
        prep_err_msg,
        paired_df,
        missing_report,
    ) = execute_v13_data_preparation_step(df_raw)

    n_complete_participants = float(len(paired_df)) if paired_df is not None else 0.0
    n_excluded_for_nan_policy = safe_float(missing_report.get("n_excluded_for_nan_policy", np.nan))
    n_participants_with_nan = safe_float(missing_report.get("n_participants_with_nan", np.nan))

    evaluated_rows: List[SimulationResultRow] = []

    for metric_index, metric_name in enumerate(EFFECT_METRICS):
        if metric_name == "raw_mean_difference":
            true_effect_val = true_raw_effect
        elif metric_name == "cohen_dz":
            true_effect_val = float(true_dz) if true_dz is not None else float("nan")
        else:
            raise ValueError(f"Métrique inconnue : {metric_name}")

        estimand_is_defined = math.isfinite(true_effect_val)
        bootstrap_seed = generate_deterministic_seed(base_seed, simulation_index, 101 + metric_index)
        threshold = get_metric_threshold(metric_name)
        min_pairs = get_min_complete_pairs(metric_name)

        base_record_kwargs = {
            "protocol_version": PROTOCOL_VERSION,
            "v13_version": getattr(v13, "__version__", "UNKNOWN"),
            "family": family,
            "n": int(n),
            "target_dz": float(target_dz),
            "missingness": float(missingness),
            "simulation": int(simulation_index),
            "metric": metric_name,
            "true_effect": float(true_effect_val) if estimand_is_defined else float("nan"),
            "estimand_defined": bool(estimand_is_defined),
            "min_effect": threshold,
            "expected_direction": EXPECTED_DIRECTION,
            "n_bootstrap_requested_audit": int(n_bootstrap),
            "bootstrap_seed": int(bootstrap_seed),
            "validate_manipulation_called": False,
            "n_complete_participants": n_complete_participants,
            "n_excluded_for_nan_policy": n_excluded_for_nan_policy,
            "n_participants_with_nan": n_participants_with_nan,
            "point_estimate": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "ci_available": False,
            "ci_width": float("nan"),
            "n_bootstrap_requested_v13": float("nan"),
            "n_bootstrap_valid": float("nan"),
            "bootstrap_valid_rate": float("nan"),
            "validated": None,
            "coverage": False if estimand_is_defined else None,
            "point_error": float("nan"),
            "squared_error": float("nan"),
        }

        if prep_status == "contract_violation":
            evaluated_rows.append(
                SimulationResultRow(
                    status=SimulationStatus.INVALID_CONTRACT.value,
                    error_type=prep_err_type,
                    error_message=prep_err_msg,
                    **base_record_kwargs,
                )
            )
            continue

        if prep_status != "ok":
            evaluated_rows.append(
                SimulationResultRow(
                    status=SimulationStatus.EXECUTION_ERROR.value,
                    error_type=f"PrepareDataError_{prep_err_type}",
                    error_message=prep_err_msg,
                    **base_record_kwargs,
                )
            )
            continue

        if n_complete_participants < float(min_pairs):
            evaluated_rows.append(
                SimulationResultRow(
                    status=SimulationStatus.INSUFFICIENT_DATA.value,
                    error_type="InsufficientCompletePairs",
                    error_message=(
                        f"Paires complètes insuffisantes pour {metric_name} : "
                        f"{int(n_complete_participants)} observée(s), {min_pairs} requise(s) "
                        f"(contrat V13.1)."
                    ),
                    **base_record_kwargs,
                )
            )
            continue

        assert paired_df is not None
        paired_control = paired_df["plasticity_control"].to_numpy(dtype=np.float64)
        paired_perturbed = paired_df["plasticity_perturbed"].to_numpy(dtype=np.float64)
        paired_diffs = paired_control - paired_perturbed

        if metric_name == "cohen_dz":
            paired_diff_sd = float(np.std(paired_diffs, ddof=1))
            if paired_diff_sd == 0.0:
                evaluated_rows.append(
                    SimulationResultRow(
                        status=SimulationStatus.NOT_ESTIMABLE.value,
                        error_type="ZeroDifferenceVariance",
                        error_message=(
                            "Écart-type empirique (ddof=1) des différences "
                            "control - perturbed nul : cohen_dz indéfini."
                        ),
                        **base_record_kwargs,
                    )
                )
                continue

        called_flag = True
        try:
            v13_result = v13.validate_manipulation(
                df=df_raw,
                plasticity_col="plasticity_index",
                group_col="plasticity",
                participant_col="participant",
                min_effect=threshold,
                effect_metric=metric_name,
                expected_direction=EXPECTED_DIRECTION,
                nan_policy=NAN_POLICY,
                min_valid_per_condition=MIN_VALID_PER_CONDITION,
                ci_level=CI_LEVEL,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
            )

            validate_v13_result_schema(
                v13_result,
                expected_metric=metric_name,
                estimand_defined=estimand_is_defined,
                expected_threshold=threshold,
                expected_direction=EXPECTED_DIRECTION,
                expected_n_bootstrap=n_bootstrap,
            )

            point_est = safe_float(v13_result.get("effect_value"))
            ci_low_val = safe_float(v13_result.get("ci_low"))
            ci_high_val = safe_float(v13_result.get("ci_high"))
            ci_is_avail = bool(safe_bool(v13_result.get("ci_available")))

            if ci_is_avail and math.isfinite(ci_low_val) and math.isfinite(ci_high_val):
                ci_width_val = ci_high_val - ci_low_val
            else:
                ci_width_val = float("nan")

            if estimand_is_defined and math.isfinite(point_est):
                point_err_val = point_est - true_effect_val
                sq_err_val = point_err_val ** 2
            else:
                point_err_val = float("nan")
                sq_err_val = float("nan")

            if estimand_is_defined:
                empirical_cov: Optional[bool] = bool(
                    ci_is_avail
                    and math.isfinite(ci_low_val)
                    and math.isfinite(ci_high_val)
                    and (ci_low_val <= true_effect_val <= ci_high_val)
                )
            else:
                empirical_cov = None

            success_record_kwargs = dict(base_record_kwargs)
            success_record_kwargs.update({
                "validate_manipulation_called": called_flag,
                "point_estimate": point_est,
                "ci_low": ci_low_val,
                "ci_high": ci_high_val,
                "ci_available": ci_is_avail,
                "ci_width": ci_width_val,
                "n_bootstrap_requested_v13": safe_float(v13_result.get("n_bootstrap_requested")),
                "n_bootstrap_valid": safe_float(v13_result.get("n_bootstrap_valid")),
                "bootstrap_valid_rate": safe_float(v13_result.get("bootstrap_valid_rate")),
                "validated": safe_bool(v13_result.get("valide")),
                "coverage": empirical_cov,
                "point_error": point_err_val,
                "squared_error": sq_err_val,
            })

            evaluated_rows.append(
                SimulationResultRow(
                    status=SimulationStatus.OK.value,
                    error_type=None,
                    error_message=None,
                    **success_record_kwargs,
                )
            )

        except V13ContractViolation as exc:
            fail_kwargs = dict(base_record_kwargs)
            fail_kwargs["validate_manipulation_called"] = called_flag
            evaluated_rows.append(
                SimulationResultRow(
                    status=SimulationStatus.INVALID_CONTRACT.value,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    **fail_kwargs,
                )
            )

        except Exception as exc:
            fail_kwargs = dict(base_record_kwargs)
            fail_kwargs["validate_manipulation_called"] = called_flag
            evaluated_rows.append(
                SimulationResultRow(
                    status=SimulationStatus.EXECUTION_ERROR.value,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    **fail_kwargs,
                )
            )

    return evaluated_rows


# ==============================================================================
# SCÉNARIOS ET CHARGE
# ==============================================================================

def enumerate_experimental_scenarios() -> Generator[ScenarioParameters, None, None]:
    global_index = 0
    for family in FAMILIES:
        for n_size in SAMPLE_SIZES:
            for t_dz in TARGET_DZ:
                for miss in MISSINGNESS_LEVELS:
                    yield ScenarioParameters(
                        scenario_index=global_index,
                        family=family,
                        n=n_size,
                        target_dz=t_dz,
                        missingness=miss,
                    )
                    global_index += 1


def get_total_scenario_count() -> int:
    return (
        len(FAMILIES)
        * len(SAMPLE_SIZES)
        * len(TARGET_DZ)
        * len(MISSINGNESS_LEVELS)
    )


@dataclasses.dataclass(frozen=True)
class WorkloadTelemetry:
    total_scenarios: int
    n_simulations_per_scenario: int
    n_bootstrap_replications: int
    mc_validation_calls: int
    mc_bootstrap_resamples: int
    stability_enabled: bool
    stability_datasets: int
    stability_bootstrap_seeds: int
    stability_validation_calls: int
    stability_bootstrap_resamples: int
    aggregate_validation_calls: int
    aggregate_bootstrap_resamples: int

    def display_cli_summary(self) -> None:
        print()
        print("=" * 80)
        print("ÉVALUATION PRÉDICTIVE DE LA CHARGE STOCHASTIQUE THÉORIQUE (AUDIT PROTOCOL)")
        print("=" * 80)
        print(f"Scénarios factoriels audités          : {format_iso_ca_int(self.total_scenarios)}")
        print(f"Simulations par cellule (Monte Carlo) : {format_iso_ca_int(self.n_simulations_per_scenario)}")
        print(f"Réplications bootstrap par appel      : {format_iso_ca_int(self.n_bootstrap_replications)}")
        print("-" * 80)
        print(f"Appels V13.1 prévus [Monte Carlo]     : {format_iso_ca_int(self.mc_validation_calls)}")
        print(f"Rééchantillonnages prévus [MC]        : {format_iso_ca_int(self.mc_bootstrap_resamples)}")
        print("-" * 80)
        print(f"Audit de Stabilité activé             : {'OUI' if self.stability_enabled else 'NON'}")
        if self.stability_enabled:
            print(f"  - Datasets fixes par scénario       : {format_iso_ca_int(self.stability_datasets)}")
            print(f"  - Graines bootstrap par dataset     : {format_iso_ca_int(self.stability_bootstrap_seeds)}")
            print(f"  - Appels V13.1 prévus [Stabilité]   : {format_iso_ca_int(self.stability_validation_calls)}")
            print(f"  - Rééchantillonnages prévus [Stab.] : {format_iso_ca_int(self.stability_bootstrap_resamples)}")
        print("-" * 80)
        print(f"TOTAL GLOBAL D'APPELS V13.1 PRÉVUS    : {format_iso_ca_int(self.aggregate_validation_calls)}")
        print(f"TOTAL GLOBAL RÉÉCHANTILLONNAGES PRÉVUS: {format_iso_ca_int(self.aggregate_bootstrap_resamples)}")
        print(f"Plafond de sécurité sans --force-large: {format_iso_ca_int(MAX_ESTIMATED_BOOTSTRAP_RESAMPLES)}")
        print("=" * 80)
        print()


def compute_protocol_workload(
    n_simulations: int,
    n_bootstrap: int,
    stability_enabled: bool,
    n_stability_datasets: int,
    n_stability_seeds: int,
) -> WorkloadTelemetry:
    scenarios = get_total_scenario_count()
    metrics_count = len(EFFECT_METRICS)

    mc_calls = scenarios * n_simulations * metrics_count
    mc_resamples = mc_calls * n_bootstrap

    if stability_enabled:
        stab_calls = scenarios * n_stability_datasets * n_stability_seeds * metrics_count
        stab_resamples = stab_calls * n_bootstrap
    else:
        stab_calls = 0
        stab_resamples = 0

    return WorkloadTelemetry(
        total_scenarios=scenarios,
        n_simulations_per_scenario=n_simulations,
        n_bootstrap_replications=n_bootstrap,
        mc_validation_calls=mc_calls,
        mc_bootstrap_resamples=mc_resamples,
        stability_enabled=stability_enabled,
        stability_datasets=n_stability_datasets,
        stability_bootstrap_seeds=n_stability_seeds,
        stability_validation_calls=stab_calls,
        stability_bootstrap_resamples=stab_resamples,
        aggregate_validation_calls=mc_calls + stab_calls,
        aggregate_bootstrap_resamples=mc_resamples + stab_resamples,
    )


# ==============================================================================
# AGRÉGATION MONTE CARLO
# ==============================================================================

def summarize_simulation_details(details_df: pd.DataFrame) -> pd.DataFrame:
    group_dimensions = ["family", "n", "target_dz", "missingness", "metric"]
    summary_records: List[Dict[str, Any]] = []

    for keys, group in details_df.groupby(group_dimensions, dropna=False):
        family, n_size, target_dz, missingness, metric = keys

        is_estimand_defined = group["estimand_defined"].eq(True)
        n_total_cell = len(group)
        n_defined_cell = int(is_estimand_defined.sum())

        mask_status_ok = group["status"].eq(SimulationStatus.OK.value)
        mask_status_insufficient = group["status"].eq(SimulationStatus.INSUFFICIENT_DATA.value)
        mask_status_not_estimable = group["status"].eq(SimulationStatus.NOT_ESTIMABLE.value)
        mask_status_error = group["status"].eq(SimulationStatus.EXECUTION_ERROR.value)
        mask_status_contract = group["status"].eq(SimulationStatus.INVALID_CONTRACT.value)

        n_ok = int(mask_status_ok.sum())
        n_insufficient = int(mask_status_insufficient.sum())
        n_not_estimable = int(mask_status_not_estimable.sum())
        n_errors = int(mask_status_error.sum())
        n_contract = int(mask_status_contract.sum())

        mask_ci_available = mask_status_ok & group["ci_available"].fillna(False).astype(bool)
        n_ci_available = int(mask_ci_available.sum())

        series_cov_uncond = group.loc[is_estimand_defined, "coverage"]
        cov_uncond_successes = int(series_cov_uncond.fillna(False).astype(bool).sum())
        cov_uncond_rate = (
            float(cov_uncond_successes) / float(n_defined_cell)
            if n_defined_cell > 0 else float("nan")
        )

        series_cov_cond = group.loc[is_estimand_defined & mask_ci_available, "coverage"].dropna()
        cov_cond_successes = int(series_cov_cond.astype(bool).sum())
        cov_cond_denominator = len(series_cov_cond)
        cov_cond_rate = (
            float(cov_cond_successes) / float(cov_cond_denominator)
            if cov_cond_denominator > 0 else float("nan")
        )

        series_point = group.loc[is_estimand_defined & mask_status_ok, "point_estimate"].dropna()
        series_errors = group.loc[is_estimand_defined & mask_status_ok, "point_error"].dropna()
        series_sq_errors = group.loc[is_estimand_defined & mask_status_ok, "squared_error"].dropna()
        series_ci_widths = group.loc[mask_ci_available, "ci_width"].dropna()
        series_bootstrap_rates = group.loc[mask_status_ok, "bootstrap_valid_rate"].dropna()
        series_n_complete = group["n_complete_participants"].dropna()
        series_validated = group.loc[is_estimand_defined & mask_status_ok, "validated"].dropna()

        if len(series_sq_errors) > 0:
            mean_sq_err = float(series_sq_errors.mean())
            rmse_val = math.sqrt(mean_sq_err) if mean_sq_err >= 0.0 else float("nan")
        else:
            rmse_val = float("nan")

        summary_records.append({
            "family": family,
            "n": int(n_size),
            "target_dz": float(target_dz),
            "missingness": float(missingness),
            "metric": metric,
            "n_total": n_total_cell,
            "n_estimand_defined": n_defined_cell,
            "n_status_ok": n_ok,
            "n_insufficient_data": n_insufficient,
            "n_not_estimable": n_not_estimable,
            "n_errors": n_errors,
            "n_invalid_contract": n_contract,
            "error_rate": float(n_errors) / float(n_total_cell) if n_total_cell > 0 else float("nan"),
            "contract_violation_rate": (
                float(n_contract) / float(n_total_cell) if n_total_cell > 0 else float("nan")
            ),
            "insufficient_data_rate": (
                float(n_insufficient) / float(n_total_cell) if n_total_cell > 0 else float("nan")
            ),
            "not_estimable_rate": (
                float(n_not_estimable) / float(n_total_cell) if n_total_cell > 0 else float("nan")
            ),
            "mean_n_complete": float(series_n_complete.mean()) if len(series_n_complete) else float("nan"),
            "n_point_estimate_available": len(series_point),
            "point_estimate_rate": (
                float(len(series_point)) / float(n_defined_cell) if n_defined_cell > 0 else float("nan")
            ),
            "n_ci_available": n_ci_available,
            "ci_availability_rate": (
                float(n_ci_available) / float(n_defined_cell) if n_defined_cell > 0 else float("nan")
            ),
            "coverage_unconditional": cov_uncond_rate,
            "coverage_unconditional_n": cov_uncond_successes,
            "coverage_unconditional_den": n_defined_cell,
            "coverage_conditional": cov_cond_rate,
            "coverage_conditional_n": cov_cond_successes,
            "coverage_conditional_den": cov_cond_denominator,
            "mean_point_estimate": float(series_point.mean()) if len(series_point) else float("nan"),
            "bias": float(series_errors.mean()) if len(series_errors) else float("nan"),
            "rmse": rmse_val,
            "mean_ci_width": float(series_ci_widths.mean()) if len(series_ci_widths) else float("nan"),
            "median_ci_width": float(series_ci_widths.median()) if len(series_ci_widths) else float("nan"),
            "mean_bootstrap_valid_rate": (
                float(series_bootstrap_rates.mean()) if len(series_bootstrap_rates) else float("nan")
            ),
            "validation_rate": (
                float(series_validated.mean()) if len(series_validated) else float("nan")
            ),
        })

    return pd.DataFrame(summary_records).sort_values(group_dimensions).reset_index(drop=True)


# ==============================================================================
# AUDIT DE STABILITÉ CONDITIONNELLE
# ==============================================================================

def execute_conditional_stability_audit(
    base_seed: int,
    n_bootstrap: int,
    n_datasets: int,
    n_bootstrap_seeds: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    stability_detail_rows: List[StabilityDetailRow] = []
    dataset_summary_rows: List[Dict[str, Any]] = []
    progress_counter = 0

    for scenario in enumerate_experimental_scenarios():
        for d_idx in range(n_datasets):
            d_seed = generate_deterministic_seed(base_seed, 7000, scenario.scenario_index, d_idx)
            rng_dataset = np.random.default_rng(d_seed)

            differences, true_raw_effect, true_dz = generate_ground_truth_differences(
                family=scenario.family, n=scenario.n, target_dz=scenario.target_dz, rng=rng_dataset,
            )

            d_missing_seed = generate_deterministic_seed(base_seed, 8000, scenario.scenario_index, d_idx)
            rng_missing = np.random.default_rng(d_missing_seed)

            df_fixed = construct_paired_long_dataframe(
                differences=differences, missingness=scenario.missingness, rng=rng_missing,
            )

            (
                prep_status, prep_err_type, prep_err_msg, paired_df, missing_report,
            ) = execute_v13_data_preparation_step(df_fixed)

            n_complete_val = float(len(paired_df)) if paired_df is not None else 0.0

            for metric_idx, metric_name in enumerate(EFFECT_METRICS):
                if metric_name == "raw_mean_difference":
                    true_effect = true_raw_effect
                elif metric_name == "cohen_dz":
                    true_effect = float(true_dz) if true_dz is not None else float("nan")
                else:
                    raise ValueError(f"Métrique inconnue : {metric_name}")

                estimand_defined = math.isfinite(true_effect)
                threshold = get_metric_threshold(metric_name)
                min_pairs = get_min_complete_pairs(metric_name)

                is_zero_diff_sd_for_dz = False
                if prep_status == "ok" and n_complete_val >= float(min_pairs) and metric_name == "cohen_dz":
                    assert paired_df is not None
                    stab_control = paired_df["plasticity_control"].to_numpy(dtype=np.float64)
                    stab_perturbed = paired_df["plasticity_perturbed"].to_numpy(dtype=np.float64)
                    stab_diffs = stab_control - stab_perturbed
                    is_zero_diff_sd_for_dz = float(np.std(stab_diffs, ddof=1)) == 0.0

                arr_point: List[float] = []
                arr_ci_low: List[float] = []
                arr_ci_high: List[float] = []
                arr_ci_width: List[float] = []
                arr_coverage: List[Optional[bool]] = []
                arr_availability: List[bool] = []
                arr_boot_rate: List[float] = []
                arr_validated: List[Optional[bool]] = []
                cell_errors_count = 0
                cell_insufficient_count = 0
                cell_not_estimable_count = 0
                cell_contract_count = 0

                for b_idx in range(n_bootstrap_seeds):
                    b_seed = generate_deterministic_seed(
                        base_seed, 9000, scenario.scenario_index, d_idx, metric_idx, b_idx,
                    )

                    if prep_status == "contract_violation":
                        cell_contract_count += 1
                        arr_point.append(float("nan"))
                        arr_ci_low.append(float("nan"))
                        arr_ci_high.append(float("nan"))
                        arr_ci_width.append(float("nan"))
                        arr_availability.append(False)
                        arr_boot_rate.append(float("nan"))
                        arr_validated.append(None)
                        arr_coverage.append(False if estimand_defined else None)

                        stability_detail_rows.append(
                            StabilityDetailRow(
                                scenario_index=scenario.scenario_index,
                                family=scenario.family,
                                n=scenario.n,
                                target_dz=scenario.target_dz,
                                missingness=scenario.missingness,
                                dataset_index=d_idx,
                                dataset_seed=d_seed,
                                metric=metric_name,
                                bootstrap_index=b_idx,
                                bootstrap_seed=b_seed,
                                n_bootstrap_requested_audit=int(n_bootstrap),
                                true_effect=true_effect,
                                estimand_defined=estimand_defined,
                                validate_manipulation_called=False,
                                status=SimulationStatus.INVALID_CONTRACT.value,
                                point_estimate=float("nan"),
                                ci_low=float("nan"),
                                ci_high=float("nan"),
                                ci_width=float("nan"),
                                ci_available=False,
                                coverage=False if estimand_defined else None,
                                n_bootstrap_requested_v13=float("nan"),
                                n_bootstrap_valid=float("nan"),
                                bootstrap_valid_rate=float("nan"),
                                validated=None,
                                error_type=prep_err_type,
                                error_message=prep_err_msg,
                            )
                        )
                        continue

                    if prep_status != "ok":
                        cell_errors_count += 1
                        arr_point.append(float("nan"))
                        arr_ci_low.append(float("nan"))
                        arr_ci_high.append(float("nan"))
                        arr_ci_width.append(float("nan"))
                        arr_availability.append(False)
                        arr_boot_rate.append(float("nan"))
                        arr_validated.append(None)
                        arr_coverage.append(False if estimand_defined else None)

                        stability_detail_rows.append(
                            StabilityDetailRow(
                                scenario_index=scenario.scenario_index,
                                family=scenario.family,
                                n=scenario.n,
                                target_dz=scenario.target_dz,
                                missingness=scenario.missingness,
                                dataset_index=d_idx,
                                dataset_seed=d_seed,
                                metric=metric_name,
                                bootstrap_index=b_idx,
                                bootstrap_seed=b_seed,
                                n_bootstrap_requested_audit=int(n_bootstrap),
                                true_effect=true_effect,
                                estimand_defined=estimand_defined,
                                validate_manipulation_called=False,
                                status=SimulationStatus.EXECUTION_ERROR.value,
                                point_estimate=float("nan"),
                                ci_low=float("nan"),
                                ci_high=float("nan"),
                                ci_width=float("nan"),
                                ci_available=False,
                                coverage=False if estimand_defined else None,
                                n_bootstrap_requested_v13=float("nan"),
                                n_bootstrap_valid=float("nan"),
                                bootstrap_valid_rate=float("nan"),
                                validated=None,
                                error_type=f"PrepareDataError_{prep_err_type}",
                                error_message=prep_err_msg,
                            )
                        )
                        continue

                    if n_complete_val < float(min_pairs):
                        cell_insufficient_count += 1
                        arr_point.append(float("nan"))
                        arr_ci_low.append(float("nan"))
                        arr_ci_high.append(float("nan"))
                        arr_ci_width.append(float("nan"))
                        arr_availability.append(False)
                        arr_boot_rate.append(float("nan"))
                        arr_validated.append(None)
                        arr_coverage.append(False if estimand_defined else None)

                        stability_detail_rows.append(
                            StabilityDetailRow(
                                scenario_index=scenario.scenario_index,
                                family=scenario.family,
                                n=scenario.n,
                                target_dz=scenario.target_dz,
                                missingness=scenario.missingness,
                                dataset_index=d_idx,
                                dataset_seed=d_seed,
                                metric=metric_name,
                                bootstrap_index=b_idx,
                                bootstrap_seed=b_seed,
                                n_bootstrap_requested_audit=int(n_bootstrap),
                                true_effect=true_effect,
                                estimand_defined=estimand_defined,
                                validate_manipulation_called=False,
                                status=SimulationStatus.INSUFFICIENT_DATA.value,
                                point_estimate=float("nan"),
                                ci_low=float("nan"),
                                ci_high=float("nan"),
                                ci_width=float("nan"),
                                ci_available=False,
                                coverage=False if estimand_defined else None,
                                n_bootstrap_requested_v13=float("nan"),
                                n_bootstrap_valid=float("nan"),
                                bootstrap_valid_rate=float("nan"),
                                validated=None,
                                error_type="InsufficientCompletePairs",
                                error_message=(
                                    f"Paires complètes insuffisantes pour {metric_name} : "
                                    f"{int(n_complete_val)} observée(s), {min_pairs} requise(s) "
                                    f"(contrat V13.1)."
                                ),
                            )
                        )
                        continue

                    if is_zero_diff_sd_for_dz:
                        cell_not_estimable_count += 1
                        arr_point.append(float("nan"))
                        arr_ci_low.append(float("nan"))
                        arr_ci_high.append(float("nan"))
                        arr_ci_width.append(float("nan"))
                        arr_availability.append(False)
                        arr_boot_rate.append(float("nan"))
                        arr_validated.append(None)
                        arr_coverage.append(False if estimand_defined else None)

                        stability_detail_rows.append(
                            StabilityDetailRow(
                                scenario_index=scenario.scenario_index,
                                family=scenario.family,
                                n=scenario.n,
                                target_dz=scenario.target_dz,
                                missingness=scenario.missingness,
                                dataset_index=d_idx,
                                dataset_seed=d_seed,
                                metric=metric_name,
                                bootstrap_index=b_idx,
                                bootstrap_seed=b_seed,
                                n_bootstrap_requested_audit=int(n_bootstrap),
                                true_effect=true_effect,
                                estimand_defined=estimand_defined,
                                validate_manipulation_called=False,
                                status=SimulationStatus.NOT_ESTIMABLE.value,
                                point_estimate=float("nan"),
                                ci_low=float("nan"),
                                ci_high=float("nan"),
                                ci_width=float("nan"),
                                ci_available=False,
                                coverage=False if estimand_defined else None,
                                n_bootstrap_requested_v13=float("nan"),
                                n_bootstrap_valid=float("nan"),
                                bootstrap_valid_rate=float("nan"),
                                validated=None,
                                error_type="ZeroDifferenceVariance",
                                error_message=(
                                    "Écart-type empirique (ddof=1) des différences "
                                    "control - perturbed nul : cohen_dz indéfini."
                                ),
                            )
                        )
                        continue

                    called_flag = True
                    try:
                        v13_res = v13.validate_manipulation(
                            df=df_fixed,
                            plasticity_col="plasticity_index",
                            group_col="plasticity",
                            participant_col="participant",
                            min_effect=threshold,
                            effect_metric=metric_name,
                            expected_direction=EXPECTED_DIRECTION,
                            nan_policy=NAN_POLICY,
                            min_valid_per_condition=MIN_VALID_PER_CONDITION,
                            ci_level=CI_LEVEL,
                            n_bootstrap=n_bootstrap,
                            seed=b_seed,
                        )

                        validate_v13_result_schema(
                            v13_res,
                            expected_metric=metric_name,
                            estimand_defined=estimand_defined,
                            expected_threshold=threshold,
                            expected_direction=EXPECTED_DIRECTION,
                            expected_n_bootstrap=n_bootstrap,
                        )

                        pt_val = safe_float(v13_res.get("effect_value"))
                        low_val = safe_float(v13_res.get("ci_low"))
                        high_val = safe_float(v13_res.get("ci_high"))
                        avail_val = bool(safe_bool(v13_res.get("ci_available")))

                        if avail_val and math.isfinite(low_val) and math.isfinite(high_val):
                            w_val = high_val - low_val
                        else:
                            w_val = float("nan")

                        if estimand_defined and avail_val and math.isfinite(low_val) and math.isfinite(high_val):
                            cov_val = bool(low_val <= true_effect <= high_val)
                        else:
                            cov_val = False if estimand_defined else None

                        req_v13_val = safe_float(v13_res.get("n_bootstrap_requested"))
                        valid_v13_val = safe_float(v13_res.get("n_bootstrap_valid"))
                        b_rate_val = safe_float(v13_res.get("bootstrap_valid_rate"))
                        val_decision = safe_bool(v13_res.get("valide"))

                        arr_point.append(pt_val)
                        arr_ci_low.append(low_val)
                        arr_ci_high.append(high_val)
                        arr_ci_width.append(w_val)
                        arr_coverage.append(cov_val)
                        arr_availability.append(avail_val)
                        arr_boot_rate.append(b_rate_val)
                        arr_validated.append(val_decision)

                        stability_detail_rows.append(
                            StabilityDetailRow(
                                scenario_index=scenario.scenario_index,
                                family=scenario.family,
                                n=scenario.n,
                                target_dz=scenario.target_dz,
                                missingness=scenario.missingness,
                                dataset_index=d_idx,
                                dataset_seed=d_seed,
                                metric=metric_name,
                                bootstrap_index=b_idx,
                                bootstrap_seed=b_seed,
                                n_bootstrap_requested_audit=int(n_bootstrap),
                                true_effect=true_effect,
                                estimand_defined=estimand_defined,
                                validate_manipulation_called=called_flag,
                                status=SimulationStatus.OK.value,
                                point_estimate=pt_val,
                                ci_low=low_val,
                                ci_high=high_val,
                                ci_width=w_val,
                                ci_available=avail_val,
                                coverage=cov_val,
                                n_bootstrap_requested_v13=req_v13_val,
                                n_bootstrap_valid=valid_v13_val,
                                bootstrap_valid_rate=b_rate_val,
                                validated=val_decision,
                                error_type=None,
                                error_message=None,
                            )
                        )

                    except V13ContractViolation as exc:
                        cell_contract_count += 1
                        arr_point.append(float("nan"))
                        arr_ci_low.append(float("nan"))
                        arr_ci_high.append(float("nan"))
                        arr_ci_width.append(float("nan"))
                        arr_availability.append(False)
                        arr_boot_rate.append(float("nan"))
                        arr_validated.append(None)
                        arr_coverage.append(False if estimand_defined else None)

                        stability_detail_rows.append(
                            StabilityDetailRow(
                                scenario_index=scenario.scenario_index,
                                family=scenario.family,
                                n=scenario.n,
                                target_dz=scenario.target_dz,
                                missingness=scenario.missingness,
                                dataset_index=d_idx,
                                dataset_seed=d_seed,
                                metric=metric_name,
                                bootstrap_index=b_idx,
                                bootstrap_seed=b_seed,
                                n_bootstrap_requested_audit=int(n_bootstrap),
                                true_effect=true_effect,
                                estimand_defined=estimand_defined,
                                validate_manipulation_called=called_flag,
                                status=SimulationStatus.INVALID_CONTRACT.value,
                                point_estimate=float("nan"),
                                ci_low=float("nan"),
                                ci_high=float("nan"),
                                ci_width=float("nan"),
                                ci_available=False,
                                coverage=False if estimand_defined else None,
                                n_bootstrap_requested_v13=float("nan"),
                                n_bootstrap_valid=float("nan"),
                                bootstrap_valid_rate=float("nan"),
                                validated=None,
                                error_type=type(exc).__name__,
                                error_message=str(exc),
                            )
                        )

                    except Exception as exc:
                        cell_errors_count += 1
                        arr_point.append(float("nan"))
                        arr_ci_low.append(float("nan"))
                        arr_ci_high.append(float("nan"))
                        arr_ci_width.append(float("nan"))
                        arr_availability.append(False)
                        arr_boot_rate.append(float("nan"))
                        arr_validated.append(None)
                        arr_coverage.append(False if estimand_defined else None)

                        stability_detail_rows.append(
                            StabilityDetailRow(
                                scenario_index=scenario.scenario_index,
                                family=scenario.family,
                                n=scenario.n,
                                target_dz=scenario.target_dz,
                                missingness=scenario.missingness,
                                dataset_index=d_idx,
                                dataset_seed=d_seed,
                                metric=metric_name,
                                bootstrap_index=b_idx,
                                bootstrap_seed=b_seed,
                                n_bootstrap_requested_audit=int(n_bootstrap),
                                true_effect=true_effect,
                                estimand_defined=estimand_defined,
                                validate_manipulation_called=called_flag,
                                status=SimulationStatus.EXECUTION_ERROR.value,
                                point_estimate=float("nan"),
                                ci_low=float("nan"),
                                ci_high=float("nan"),
                                ci_width=float("nan"),
                                ci_available=False,
                                coverage=False if estimand_defined else None,
                                n_bootstrap_requested_v13=float("nan"),
                                n_bootstrap_valid=float("nan"),
                                bootstrap_valid_rate=float("nan"),
                                validated=None,
                                error_type=type(exc).__name__,
                                error_message=str(exc),
                            )
                        )

                np_pt = np.asarray(arr_point, dtype=np.float64)
                np_low = np.asarray(arr_ci_low, dtype=np.float64)
                np_high = np.asarray(arr_ci_high, dtype=np.float64)
                np_w = np.asarray(arr_ci_width, dtype=np.float64)
                np_avail = np.asarray(arr_availability, dtype=bool)
                np_br = np.asarray(arr_boot_rate, dtype=np.float64)

                valid_cov_elements = [x for x in arr_coverage if x is not None]
                if estimand_defined and len(valid_cov_elements) > 0:
                    cov_uncond_dataset = (
                        float(sum(bool(x) for x in valid_cov_elements))
                        / float(len(valid_cov_elements))
                    )
                else:
                    cov_uncond_dataset = float("nan")

                if estimand_defined:
                    valid_decisions = [x for x in arr_validated if x is not None]
                    val_rate_dataset = (
                        float(np.mean(valid_decisions)) if len(valid_decisions) else float("nan")
                    )
                else:
                    val_rate_dataset = float("nan")

                dataset_summary_rows.append({
                    "scenario_index": scenario.scenario_index,
                    "family": scenario.family,
                    "n": scenario.n,
                    "target_dz": scenario.target_dz,
                    "missingness": scenario.missingness,
                    "dataset_index": d_idx,
                    "dataset_seed": d_seed,
                    "metric": metric_name,
                    "n_complete_participants": n_complete_val,
                    "n_bootstrap_seeds": n_bootstrap_seeds,
                    "n_errors": cell_errors_count,
                    "n_insufficient_data": cell_insufficient_count,
                    "n_not_estimable": cell_not_estimable_count,
                    "n_invalid_contract": cell_contract_count,
                    "error_rate": float(cell_errors_count) / float(n_bootstrap_seeds),
                    "contract_violation_rate": float(cell_contract_count) / float(n_bootstrap_seeds),
                    "point_estimate_mean": (
                        float(np.nanmean(np_pt)) if np.isfinite(np_pt).any() else float("nan")
                    ),
                    "point_estimate_sd_within_dataset": (
                        float(np.nanstd(np_pt, ddof=1))
                        if np.isfinite(np_pt).sum() >= 2 else float("nan")
                    ),
                    "ci_low_sd": (
                        float(np.nanstd(np_low, ddof=1))
                        if np.isfinite(np_low).sum() >= 2 else float("nan")
                    ),
                    "ci_high_sd": (
                        float(np.nanstd(np_high, ddof=1))
                        if np.isfinite(np_high).sum() >= 2 else float("nan")
                    ),
                    "ci_width_mean": (
                        float(np.nanmean(np_w)) if np.isfinite(np_w).any() else float("nan")
                    ),
                    "ci_width_sd": (
                        float(np.nanstd(np_w, ddof=1))
                        if np.isfinite(np_w).sum() >= 2 else float("nan")
                    ),
                    "ci_availability_rate": float(np_avail.mean()) if len(np_avail) else float("nan"),
                    "bootstrap_valid_rate_mean": (
                        float(np.nanmean(np_br)) if np.isfinite(np_br).any() else float("nan")
                    ),
                    "coverage_unconditional": cov_uncond_dataset,
                    "validation_rate": val_rate_dataset,
                })

                progress_counter += 1
                if progress_counter % 25 == 0:
                    sys.stdout.write(
                        f"[STABILITÉ] {progress_counter} cellules expérimentales "
                        f"(dataset x métrique) évaluées...\n"
                    )
                    sys.stdout.flush()

    df_stab_details = pd.DataFrame([row.to_dict() for row in stability_detail_rows])
    df_stab_dataset_summary = pd.DataFrame(dataset_summary_rows)
    df_stab_summary = summarize_stability_across_datasets(df_stab_dataset_summary)

    return df_stab_details, df_stab_dataset_summary, df_stab_summary


def summarize_stability_across_datasets(dataset_summary_df: pd.DataFrame) -> pd.DataFrame:
    group_dimensions = ["family", "n", "target_dz", "missingness", "metric"]
    summary_records: List[Dict[str, Any]] = []

    for keys, group in dataset_summary_df.groupby(group_dimensions, dropna=False):
        family, n_size, target_dz, missingness, metric = keys

        s_point_sd = group["point_estimate_sd_within_dataset"].dropna()
        s_ci_low_sd = group["ci_low_sd"].dropna()
        s_ci_high_sd = group["ci_high_sd"].dropna()
        s_ci_width_sd = group["ci_width_sd"].dropna()

        summary_records.append({
            "family": family,
            "n": int(n_size),
            "target_dz": float(target_dz),
            "missingness": float(missingness),
            "metric": metric,
            "n_fixed_datasets": len(group),
            "mean_within_dataset_point_sd": (
                float(s_point_sd.mean()) if len(s_point_sd) else float("nan")
            ),
            "max_within_dataset_point_sd": (
                float(s_point_sd.max()) if len(s_point_sd) else float("nan")
            ),
            "mean_ci_low_sd": float(s_ci_low_sd.mean()) if len(s_ci_low_sd) else float("nan"),
            "mean_ci_high_sd": float(s_ci_high_sd.mean()) if len(s_ci_high_sd) else float("nan"),
            "mean_ci_width_sd": float(s_ci_width_sd.mean()) if len(s_ci_width_sd) else float("nan"),
            "mean_ci_availability_rate": float(group["ci_availability_rate"].mean()),
            "mean_error_rate": float(group["error_rate"].mean()),
            "mean_contract_violation_rate": float(group["contract_violation_rate"].mean()),
            "mean_bootstrap_valid_rate": float(group["bootstrap_valid_rate_mean"].mean()),
            "mean_coverage_unconditional": float(group["coverage_unconditional"].mean()),
        })

    return pd.DataFrame(summary_records).sort_values(group_dimensions).reset_index(drop=True)


# ==============================================================================
# RAPPORT : SECTION 4/5 VOLUMÉTRIE + SECTION 6 OPÉRATIONNELLE + SECTION 7 PAR MÉTRIQUE
# ==============================================================================

def _compute_metric_block(details_df: pd.DataFrame, metric: str) -> Dict[str, Any]:
    subset = details_df.loc[details_df["metric"] == metric]
    n_total = len(subset)
    n_defined = int(subset["estimand_defined"].eq(True).sum())

    n_ok = int(subset["status"].eq(SimulationStatus.OK.value).sum())
    n_insufficient = int(subset["status"].eq(SimulationStatus.INSUFFICIENT_DATA.value).sum())
    n_not_estimable = int(subset["status"].eq(SimulationStatus.NOT_ESTIMABLE.value).sum())
    n_errors = int(subset["status"].eq(SimulationStatus.EXECUTION_ERROR.value).sum())
    n_contract = int(subset["status"].eq(SimulationStatus.INVALID_CONTRACT.value).sum())

    mask_ok = subset["status"].eq(SimulationStatus.OK.value)
    mask_ci = mask_ok & subset["ci_available"].fillna(False).astype(bool)
    n_ci = int(mask_ci.sum())

    series_cov_uncond = subset.loc[subset["estimand_defined"], "coverage"]
    cov_uncond = (
        float(series_cov_uncond.fillna(False).astype(bool).mean())
        if n_defined > 0 else float("nan")
    )

    mask_cond = subset["estimand_defined"] & mask_ci
    cov_cond = (
        float(subset.loc[mask_cond, "coverage"].dropna().astype(bool).mean())
        if mask_cond.sum() > 0 else float("nan")
    )

    mask_ok_defined = subset["estimand_defined"] & mask_ok
    series_pt_err = subset.loc[mask_ok_defined, "point_error"].dropna()
    series_sq_err = subset.loc[mask_ok_defined, "squared_error"].dropna()
    series_ci_width = subset.loc[mask_ci, "ci_width"].dropna()

    bias_val = float(series_pt_err.mean()) if len(series_pt_err) else float("nan")
    if len(series_sq_err) > 0:
        mean_sq = float(series_sq_err.mean())
        rmse_val = math.sqrt(mean_sq) if mean_sq >= 0.0 else float("nan")
    else:
        rmse_val = float("nan")

    mean_ci_width = float(series_ci_width.mean()) if len(series_ci_width) else float("nan")
    median_ci_width = float(series_ci_width.median()) if len(series_ci_width) else float("nan")

    return {
        "metric": metric,
        "n_total": n_total,
        "n_defined": n_defined,
        "n_ok": n_ok,
        "n_insufficient": n_insufficient,
        "n_not_estimable": n_not_estimable,
        "n_errors": n_errors,
        "n_contract": n_contract,
        "n_ci": n_ci,
        "coverage_unconditional": cov_uncond,
        "coverage_conditional": cov_cond,
        "bias": bias_val,
        "rmse": rmse_val,
        "mean_ci_width": mean_ci_width,
        "median_ci_width": median_ci_width,
        "n_bias_samples": int(len(series_pt_err)),
        "n_rmse_samples": int(len(series_sq_err)),
    }


def _compute_real_scope_volume(
    df: Optional[pd.DataFrame],
    planned_calls: int,
    default_bootstrap: int,
) -> Dict[str, int]:
    if df is None or len(df) == 0:
        return {
            "planned_calls": int(planned_calls),
            "calls_launched": 0,
            "stopped_before_validation": 0,
            "execution_errors": 0,
            "contract_violations": 0,
            "bootstrap_resamples_requested_calls": 0,
            "bootstrap_resamples_confirmed_v13": 0,
            "bootstrap_resamples_valid": 0,
        }

    called_mask = df["validate_manipulation_called"].fillna(False).astype(bool)
    calls_launched = int(called_mask.sum())
    stopped_before_validation = int((~called_mask).sum())
    execution_errors = int(df["status"].eq(SimulationStatus.EXECUTION_ERROR.value).sum())
    contract_violations = int(df["status"].eq(SimulationStatus.INVALID_CONTRACT.value).sum())

    if "n_bootstrap_requested_audit" in df.columns and calls_launched > 0:
        audit_req = pd.to_numeric(
            df.loc[called_mask, "n_bootstrap_requested_audit"],
            errors="coerce",
        )
        valid_audit_req = audit_req[np.isfinite(audit_req)]
        if len(valid_audit_req) == calls_launched:
            resamples_requested_calls = int(round(float(valid_audit_req.sum())))
        else:
            resamples_requested_calls = int(calls_launched * default_bootstrap)
    else:
        resamples_requested_calls = int(calls_launched * default_bootstrap)

    if "n_bootstrap_requested_v13" in df.columns and calls_launched > 0:
        req_series = pd.to_numeric(
            df.loc[called_mask, "n_bootstrap_requested_v13"],
            errors="coerce",
        )
        valid_req = req_series[np.isfinite(req_series)]
        resamples_confirmed_v13 = int(round(float(valid_req.sum()))) if len(valid_req) > 0 else 0
    else:
        resamples_confirmed_v13 = 0

    if "n_bootstrap_valid" in df.columns and calls_launched > 0:
        val_series = pd.to_numeric(
            df.loc[called_mask, "n_bootstrap_valid"],
            errors="coerce",
        )
        valid_val = val_series[np.isfinite(val_series)]
        resamples_valid = int(round(float(valid_val.sum()))) if len(valid_val) > 0 else 0
    else:
        resamples_valid = 0

    return {
        "planned_calls": int(planned_calls),
        "calls_launched": calls_launched,
        "stopped_before_validation": stopped_before_validation,
        "execution_errors": execution_errors,
        "contract_violations": contract_violations,
        "bootstrap_resamples_requested_calls": resamples_requested_calls,
        "bootstrap_resamples_confirmed_v13": resamples_confirmed_v13,
        "bootstrap_resamples_valid": resamples_valid,
    }


def generate_comprehensive_audit_report(
    details_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    stability_summary_df: Optional[pd.DataFrame],
    workload: WorkloadTelemetry,
    args: argparse.Namespace,
    verdict_message: Optional[str] = None,
    stability_details_df: Optional[pd.DataFrame] = None,
) -> str:
    lines: List[str] = []

    def p(text: str = "") -> None:
        lines.append(text)

    def separator(char: str = "=", width: int = 80) -> None:
        lines.append(char * width)

    p()
    separator("=")
    p("RAPPORT SCIENTIFIQUE D'AUDIT MONTE CARLO INDUSTRIEL")
    p("VALIDATION DU CONTRAT STATISTIQUE PLASTICITY V13.1")
    separator("=")
    p()

    if verdict_message is not None:
        p("VERDICT FINAL D'AUDIT")
        separator("-")
        p(verdict_message)
        p()

    p("1. SPÉCIFICATIONS NORMATIVES DU PROTOCOLE")
    separator("-")
    p(f"Version du protocole d'audit        : {PROTOCOL_VERSION}")
    p(f"Version du moteur V13.1 exécuté     : {getattr(v13, '__version__', 'NON DISPONIBLE')}")
    p(f"Graine stochastique principale      : {args.seed}")
    p(f"Simulations Monte Carlo par cellule : {format_iso_ca_int(args.n_simulations)}")
    p(f"Réplications bootstrap par appel    : {format_iso_ca_int(args.n_bootstrap)}")
    p(f"Audit de Stabilité activé           : {'OUI' if args.stability else 'NON'}")
    p(f"Direction attendue de l'effet       : {EXPECTED_DIRECTION}")
    p(f"Niveau nominal de confiance (1 - a) : {format_iso_ca_pct(CI_LEVEL, 1)}")
    p(f"Politique de gestion des NaN        : {NAN_POLICY}")
    p(f"Minimum valide par condition        : {MIN_VALID_PER_CONDITION}")
    p("Seuils d'insuffisance (paires complètes minimales, contrat V13.1) :")
    for m_name, m_pairs in MIN_COMPLETE_PAIRS_BY_METRIC.items():
        p(f"  - {m_name:<28} : {m_pairs}")
    p()

    p("2. ESPACE EXPÉRIMENTAL AUDITÉ (DIMENSIONS FACTORIELLES)")
    separator("-")
    p(f"Familles distributionnelles ({len(FAMILIES)}) : {', '.join(FAMILIES)}")
    p(f"Tailles d'échantillons nominaux ({len(SAMPLE_SIZES)}) : {', '.join(str(x) for x in SAMPLE_SIZES)}")
    p(f"Tailles d'effet théoriques ({len(TARGET_DZ)}) : {', '.join(format_iso_ca_float(x, 2) for x in TARGET_DZ)}")
    p(f"Niveaux d'attrition MCAR ({len(MISSINGNESS_LEVELS)}) : {', '.join(format_iso_ca_pct(x, 0) for x in MISSINGNESS_LEVELS)}")
    p(f"Métriques d'effet appariées ({len(EFFECT_METRICS)}) : {', '.join(EFFECT_METRICS)}")
    p()

    p("3. SEUILS D'EFFET SUBSTANTIEL PRÉENREGISTRÉS")
    separator("-")
    for m_name, m_thresh in MIN_EFFECT_BY_METRIC.items():
        p(f"Métrique : {m_name:<28} | Seuil critique : {format_iso_ca_float(m_thresh, 4)}")
    p()

    p("4. VOLUMÉTRIE STOCHASTIQUE DE CALCUL THÉORIQUE (PRÉVUE)")
    separator("-")
    p("Valeurs théoriques prévues avant filtrage des données insuffisantes ou erreurs.")
    p(f"Nombre total de scénarios factoriels   : {format_iso_ca_int(workload.total_scenarios)}")
    p(f"Appels V13.1 prévus [Monte Carlo]      : {format_iso_ca_int(workload.mc_validation_calls)}")
    p(f"Rééchantillonnages prévus [MC]         : {format_iso_ca_int(workload.mc_bootstrap_resamples)}")
    p(f"Appels V13.1 prévus [Stabilité]        : {format_iso_ca_int(workload.stability_validation_calls)}")
    p(f"Rééchantillonnages prévus [Stabilité]  : {format_iso_ca_int(workload.stability_bootstrap_resamples)}")
    p(f"TOTAL GLOBAL D'APPELS V13.1 PRÉVUS     : {format_iso_ca_int(workload.aggregate_validation_calls)}")
    p(f"TOTAL GLOBAL RÉÉCHANTILLONNAGES PRÉVUS : {format_iso_ca_int(workload.aggregate_bootstrap_resamples)}")
    p()

    mc_vol = _compute_real_scope_volume(
        df=details_df,
        planned_calls=workload.mc_validation_calls,
        default_bootstrap=args.n_bootstrap,
    )
    stab_vol = _compute_real_scope_volume(
        df=stability_details_df,
        planned_calls=workload.stability_validation_calls,
        default_bootstrap=args.n_bootstrap,
    )

    p("5. VOLUMÉTRIE RÉELLE EXÉCUTÉE (MONTE CARLO vs STABILITÉ)")
    separator("-")
    p("Comptage fondé sur l'enregistrement explicite de validate_manipulation_called.")
    p("Note : le contrat public V13.1 rapporte n_bootstrap_requested et n_bootstrap_valid ;")
    p("les réplications valides constituent donc la borne inférieure certaine des tirages.")
    p("  [Monte Carlo]")
    p(f"    - Appels théoriquement prévus                  : {format_iso_ca_int(mc_vol['planned_calls'])}")
    p(f"    - Appels réellement lancés                     : {format_iso_ca_int(mc_vol['calls_launched'])}")
    p(f"    - Cellules arrêtées avant validation           : {format_iso_ca_int(mc_vol['stopped_before_validation'])}")
    p(f"    - Erreurs d'exécution                          : {format_iso_ca_int(mc_vol['execution_errors'])}")
    p(f"    - Violations de contrat                        : {format_iso_ca_int(mc_vol['contract_violations'])}")
    p(f"    - Réplications demandées (appels lancés)       : {format_iso_ca_int(mc_vol['bootstrap_resamples_requested_calls'])}")
    p(f"    - Réplications demandées confirmées (retours)  : {format_iso_ca_int(mc_vol['bootstrap_resamples_confirmed_v13'])}")
    p(f"    - Réplications valides (n_bootstrap_valid)     : {format_iso_ca_int(mc_vol['bootstrap_resamples_valid'])}")
    p("  [Stabilité]")
    p(f"    - Appels théoriquement prévus                  : {format_iso_ca_int(stab_vol['planned_calls'])}")
    p(f"    - Appels réellement lancés                     : {format_iso_ca_int(stab_vol['calls_launched'])}")
    p(f"    - Cellules arrêtées avant validation           : {format_iso_ca_int(stab_vol['stopped_before_validation'])}")
    p(f"    - Erreurs d'exécution                          : {format_iso_ca_int(stab_vol['execution_errors'])}")
    p(f"    - Violations de contrat                        : {format_iso_ca_int(stab_vol['contract_violations'])}")
    p(f"    - Réplications demandées (appels lancés)       : {format_iso_ca_int(stab_vol['bootstrap_resamples_requested_calls'])}")
    p(f"    - Réplications demandées confirmées (retours)  : {format_iso_ca_int(stab_vol['bootstrap_resamples_confirmed_v13'])}")
    p(f"    - Réplications valides (n_bootstrap_valid)     : {format_iso_ca_int(stab_vol['bootstrap_resamples_valid'])}")
    p()

    p("6. BILAN OPÉRATIONNEL GLOBAL (TOUTES MÉTRIQUES CONFONDUES)")
    separator("-")
    if len(details_df) == 0:
        p("Aucune cellule d'évaluation produite. Impossible d'établir un bilan.")
        p()
    else:
        n_obs_total = len(details_df)
        n_status_ok = int(details_df["status"].eq(SimulationStatus.OK.value).sum())
        n_status_insufficient = int(details_df["status"].eq(SimulationStatus.INSUFFICIENT_DATA.value).sum())
        n_status_not_estimable = int(details_df["status"].eq(SimulationStatus.NOT_ESTIMABLE.value).sum())
        n_status_errors = int(details_df["status"].eq(SimulationStatus.EXECUTION_ERROR.value).sum())
        n_status_contract = int(details_df["status"].eq(SimulationStatus.INVALID_CONTRACT.value).sum())
        n_estimand_def = int(details_df["estimand_defined"].sum())

        mask_ok = details_df["status"].eq(SimulationStatus.OK.value)
        mask_ci = mask_ok & details_df["ci_available"].fillna(False).astype(bool)
        n_ci_available = int(mask_ci.sum())

        p(f"Cellules d'évaluation exécutées      : {format_iso_ca_int(n_obs_total)}")
        p(f"Résultats V13.1 nominaux valides      : {format_iso_ca_int(n_status_ok)} "
          f"({format_iso_ca_pct(n_status_ok / n_obs_total)})")
        p(f"  dont IC effectivement disponibles   : {format_iso_ca_int(n_ci_available)} "
          f"({format_iso_ca_pct(n_ci_available / n_status_ok if n_status_ok else 0)})")
        p(f"Exclusions données insuffisantes      : {format_iso_ca_int(n_status_insufficient)} "
          f"({format_iso_ca_pct(n_status_insufficient / n_obs_total)})")
        p(f"Effets non estimables (SD diff == 0) : {format_iso_ca_int(n_status_not_estimable)} "
          f"({format_iso_ca_pct(n_status_not_estimable / n_obs_total)})")
        p(f"Erreurs d'exécution                   : {format_iso_ca_int(n_status_errors)} "
          f"({format_iso_ca_pct(n_status_errors / n_obs_total)})")
        p(f"Violations de contrat                 : {format_iso_ca_int(n_status_contract)} "
          f"({format_iso_ca_pct(n_status_contract / n_obs_total)})")
        p(f"Nombre d'estimands théoriques définis : {format_iso_ca_int(n_estimand_def)}")
        p()

    p("7. PERFORMANCES INFÉRENTIELLES STRATIFIÉES PAR MÉTRIQUE")
    separator("-")
    p("Le biais, le RMSE et la largeur d'IC ne sont pas agrégeables")
    p("entre 'raw_mean_difference' et 'cohen_dz' : ces grandeurs sont")
    p("exprimées dans des unités non commensurables. Les résultats sont")
    p("donc présentés séparément pour chaque métrique.")
    p()

    for metric_name in EFFECT_METRICS:
        block = _compute_metric_block(details_df, metric_name)
        p(f"--- Métrique : {metric_name} ---")
        p(f"  Cellules évaluées            : {format_iso_ca_int(block['n_total'])}")
        p(f"  Estimands définis            : {format_iso_ca_int(block['n_defined'])}")
        p(f"  Résultats nominaux valides   : {format_iso_ca_int(block['n_ok'])}")
        p(f"  Insuffisances                : {format_iso_ca_int(block['n_insufficient'])}")
        p(f"  Non estimables               : {format_iso_ca_int(block['n_not_estimable'])}")
        p(f"  Erreurs d'exécution          : {format_iso_ca_int(block['n_errors'])}")
        p(f"  Violations de contrat        : {format_iso_ca_int(block['n_contract'])}")
        p(f"  Intervalles de confiance     : {format_iso_ca_int(block['n_ci'])}")
        p(f"  Couverture inconditionnelle  : {format_iso_ca_pct(block['coverage_unconditional'])}")
        p(f"  Couverture conditionnelle    : {format_iso_ca_pct(block['coverage_conditional'])}")
        p(f"  Biais moyen d'estimation     : {format_iso_ca_float(block['bias'], 6)} "
          f"(n = {format_iso_ca_int(block['n_bias_samples'])})")
        p(f"  RMSE                         : {format_iso_ca_float(block['rmse'], 6)} "
          f"(n = {format_iso_ca_int(block['n_rmse_samples'])})")
        p(f"  Largeur moyenne IC           : {format_iso_ca_float(block['mean_ci_width'], 6)}")
        p(f"  Largeur médiane IC           : {format_iso_ca_float(block['median_ci_width'], 6)}")
        p()

    p("8. DIAGNOSTIC DE STABILITÉ CONDITIONNELLE DU BOOTSTRAP")
    separator("-")
    if stability_summary_df is None:
        p("L'audit de stabilité conditionnelle n'a pas été activé (--no-stability).")
    elif stability_summary_df.empty:
        p("L'audit de stabilité a été exécuté mais aucune donnée n'a pu être agrégée.")
    else:
        s_point_sd = stability_summary_df["max_within_dataset_point_sd"].dropna()
        max_pt_sd = float(s_point_sd.max()) if len(s_point_sd) else float("nan")

        s_ci_width_sd = stability_summary_df["mean_ci_width_sd"].dropna()
        mean_w_sd = float(s_ci_width_sd.mean()) if len(s_ci_width_sd) else float("nan")

        p(f"Maximum de la SD intra-dataset de effect_value : {format_iso_ca_float(max_pt_sd, 8)}")
        if math.isfinite(max_pt_sd) and max_pt_sd < 1e-11:
            p("  -> CONFORME : l'estimation ponctuelle est invariante au seed bootstrap.")
        else:
            p("  -> ATTENTION : dérive détectée dans l'estimation ponctuelle sous bootstrap.")

        p(f"Moyenne de la SD intra-dataset de la largeur IC : {format_iso_ca_float(mean_w_sd, 6)}")
        p("  -> Sensibilité stochastique des percentiles bootstrap à n fixée.")
    p()

    p("9. TAXONOMIE COMPLÈTE DES ERREURS ET DES EXCLUSIONS")
    separator("-")
    if len(details_df) == 0:
        p("Aucune observation disponible pour établir la taxonomie.")
    else:
        df_non_ok = details_df.loc[
            details_df["status"].isin([
                SimulationStatus.EXECUTION_ERROR.value,
                SimulationStatus.INSUFFICIENT_DATA.value,
                SimulationStatus.NOT_ESTIMABLE.value,
                SimulationStatus.INVALID_CONTRACT.value,
            ]),
            ["status", "metric", "error_type", "error_message"],
        ]

        if df_non_ok.empty:
            p("Aucune erreur, insuffisance, non-estimabilité ni violation de contrat recensée.")
        else:
            counts = df_non_ok.value_counts().reset_index(name="occurrence_count")
            for _, row in counts.iterrows():
                p(
                    f"[{row['status']}] Métrique: {row['metric']} | "
                    f"Type: {row['error_type']} | Occurrences: {row['occurrence_count']} | "
                    f"Détail: {row['error_message']}"
                )
    p()

    if verdict_message is not None:
        p("10. DÉCISION FINALE D'AUDIT")
        separator("-")
        p(verdict_message)
        p()

    separator("=")
    p("FIN DU RAPPORT SCIENTIFIQUE D'AUDIT")
    separator("=")
    p()

    return "\n".join(lines)


# ==============================================================================
# ÉCRITURE DES ARTÉFACTS
# ==============================================================================

def write_complete_audit_artifacts(
    output_directory: Path,
    file_prefix: str,
    details_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    stability_details_df: Optional[pd.DataFrame],
    stability_dataset_summary_df: Optional[pd.DataFrame],
    stability_summary_df: Optional[pd.DataFrame],
    report_text: str,
    write_detailed_csv: bool,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)

    if write_detailed_csv:
        details_df.to_csv(
            output_directory / f"{file_prefix}_details.csv",
            index=False, encoding=FILE_ENCODING, float_format=CSV_FLOAT_FORMAT,
        )

    summary_df.to_csv(
        output_directory / f"{file_prefix}_summary.csv",
        index=False, encoding=FILE_ENCODING, float_format=CSV_FLOAT_FORMAT,
    )

    if stability_details_df is not None:
        stability_details_df.to_csv(
            output_directory / f"{file_prefix}_stability_details.csv",
            index=False, encoding=FILE_ENCODING, float_format=CSV_FLOAT_FORMAT,
        )

    if stability_dataset_summary_df is not None:
        stability_dataset_summary_df.to_csv(
            output_directory / f"{file_prefix}_stability_dataset_summary.csv",
            index=False, encoding=FILE_ENCODING, float_format=CSV_FLOAT_FORMAT,
        )

    if stability_summary_df is not None:
        stability_summary_df.to_csv(
            output_directory / f"{file_prefix}_stability_summary.csv",
            index=False, encoding=FILE_ENCODING, float_format=CSV_FLOAT_FORMAT,
        )

    (output_directory / f"{file_prefix}_report.txt").write_text(
        report_text, encoding=FILE_ENCODING,
    )


# ==============================================================================
# CAMPAGNE MONTE CARLO
# ==============================================================================

def execute_monte_carlo_campaign(args: argparse.Namespace) -> pd.DataFrame:
    collected_rows: List[SimulationResultRow] = []
    total_scenarios = get_total_scenario_count()
    total_sim_units = total_scenarios * args.n_simulations
    completed_sims = 0
    t0 = time.time()

    for scenario in enumerate_experimental_scenarios():
        sys.stdout.write(
            f"\n[SCÉNARIO {scenario.scenario_index + 1:03d} / {total_scenarios:03d}] "
            f"Famille={scenario.family:<12} | n={scenario.n:02d} | "
            f"target_dz={scenario.target_dz:.2f} | "
            f"missingness={format_iso_ca_pct(scenario.missingness, 0)}\n"
        )
        sys.stdout.flush()

        for s_idx in range(args.n_simulations):
            global_sim_idx = (scenario.scenario_index * args.n_simulations) + s_idx
            eval_rows = run_single_simulation_cell(
                family=scenario.family,
                n=scenario.n,
                target_dz=scenario.target_dz,
                missingness=scenario.missingness,
                simulation_index=global_sim_idx,
                base_seed=args.seed,
                n_bootstrap=args.n_bootstrap,
            )
            collected_rows.extend(eval_rows)
            completed_sims += 1

            heartbeat_step = max(1, args.n_simulations // 10)
            if completed_sims % heartbeat_step == 0 or completed_sims == total_sim_units:
                pct = (float(completed_sims) / float(total_sim_units)) * 100.0
                elapsed = time.time() - t0
                rate = float(completed_sims) / elapsed if elapsed > 0 else 0.0
                sys.stdout.write(
                    f"  Progression: {completed_sims:,} / {total_sim_units:,} simulations "
                    f"({pct:.1f} %) | Vitesse: {rate:.1f} sim/s\n"
                )
                sys.stdout.flush()

    return pd.DataFrame([row.to_dict() for row in collected_rows])


# ==============================================================================
# CLI
# ==============================================================================

def parse_command_line_arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit Monte Carlo Industriel de la Validation Statistique V13.1. "
            f"Profil industriel complet : --n-simulations {INDUSTRIAL_N_SIMULATIONS} "
            f"--n-bootstrap {INDUSTRIAL_N_BOOTSTRAP} "
            f"--stability-datasets {INDUSTRIAL_N_STABILITY_DATASETS} "
            f"--stability-bootstrap-seeds {INDUSTRIAL_N_STABILITY_BOOTSTRAP_SEEDS} --force-large."
        )
    )
    parser.add_argument(
        "--n-simulations", type=int, default=DEFAULT_N_SIMULATIONS,
        help=f"Nombre de simulations indépendantes par scénario (défaut : {DEFAULT_N_SIMULATIONS}, industriel : {INDUSTRIAL_N_SIMULATIONS}).",
    )
    parser.add_argument(
        "--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP,
        help=f"Nombre de réplications bootstrap par appel V13.1 (défaut : {DEFAULT_N_BOOTSTRAP}, min {MIN_AUDIT_BOOTSTRAP}, industriel : {INDUSTRIAL_N_BOOTSTRAP}).",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"Graine pseudo-aléatoire maîtresse (défaut : {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--prefix", type=str, default="audit_monte_carlo2_v13_1",
        help="Préfixe nominatif des artéfacts en sortie.",
    )
    parser.add_argument(
        "--output-dir", type=str, default=".",
        help="Répertoire cible d'enregistrement des résultats.",
    )
    parser.add_argument(
        "--no-stability", action="store_true",
        help="Désactive l'audit de stabilité conditionnelle.",
    )
    parser.add_argument(
        "--stability-datasets", type=int, default=DEFAULT_N_STABILITY_DATASETS,
        help=f"Nombre de jeux fixes par scénario (défaut : {DEFAULT_N_STABILITY_DATASETS}, industriel : {INDUSTRIAL_N_STABILITY_DATASETS}).",
    )
    parser.add_argument(
        "--stability-bootstrap-seeds", type=int, default=DEFAULT_N_STABILITY_BOOTSTRAP_SEEDS,
        help=f"Nombre de graines bootstrap par jeu fixé (défaut : {DEFAULT_N_STABILITY_BOOTSTRAP_SEEDS}, industriel : {INDUSTRIAL_N_STABILITY_BOOTSTRAP_SEEDS}).",
    )
    parser.add_argument(
        "--force-large", action="store_true",
        help="Dépasse la limite de sécurité sur la charge combinatoire.",
    )
    parser.add_argument(
        "--no-details", action="store_true",
        help="Désactive l'écriture du CSV détaillé.",
    )
    return parser


def validate_input_parameters(args: argparse.Namespace) -> None:
    if args.n_simulations < 1:
        raise ValueError(f"--n-simulations doit être >= 1. Reçu : {args.n_simulations}")
    if args.n_bootstrap < MIN_AUDIT_BOOTSTRAP:
        raise ValueError(
            f"--n-bootstrap doit être >= {MIN_AUDIT_BOOTSTRAP}. Reçu : {args.n_bootstrap}"
        )
    if args.stability_datasets < 1:
        raise ValueError(f"--stability-datasets doit être >= 1. Reçu : {args.stability_datasets}")
    if args.stability_bootstrap_seeds < 1:
        raise ValueError(
            f"--stability-bootstrap-seeds doit être >= 1. Reçu : {args.stability_bootstrap_seeds}"
        )


# ==============================================================================
# VERDICT DE FIN D'AUDIT
# ==============================================================================

def compute_audit_verdict(
    details_df: pd.DataFrame,
    stability_details_df: Optional[pd.DataFrame] = None,
) -> Tuple[int, str]:
    """
    Verdict fondé sur les résultats Monte Carlo ET, si présents, sur ceux
    de l'audit de stabilité conditionnelle, avec vérification indépendante
    par métrique (raw_mean_difference et cohen_dz).
    """
    n_total = int(len(details_df))
    if n_total == 0:
        return (1, "AUDIT ÉCHOUÉ : aucun résultat Monte Carlo produit.")

    n_ok = int(details_df["status"].eq(SimulationStatus.OK.value).sum())
    n_insufficient = int(details_df["status"].eq(SimulationStatus.INSUFFICIENT_DATA.value).sum())
    n_not_estimable = int(details_df["status"].eq(SimulationStatus.NOT_ESTIMABLE.value).sum())
    n_errors = int(details_df["status"].eq(SimulationStatus.EXECUTION_ERROR.value).sum())
    n_contract = int(details_df["status"].eq(SimulationStatus.INVALID_CONTRACT.value).sum())

    mask_ok = details_df["status"].eq(SimulationStatus.OK.value)
    mask_ci = mask_ok & details_df["ci_available"].fillna(False).astype(bool)
    n_ci_available = int(mask_ci.sum())

    n_stab_total = 0
    n_stab_ok = 0
    n_stab_insufficient = 0
    n_stab_not_estimable = 0
    n_stab_errors = 0
    n_stab_contract = 0
    n_stab_ci = 0
    stability_was_empty = False

    if stability_details_df is not None:
        if len(stability_details_df) == 0:
            stability_was_empty = True
        else:
            n_stab_total = int(len(stability_details_df))
            n_stab_ok = int(stability_details_df["status"].eq(SimulationStatus.OK.value).sum())
            n_stab_insufficient = int(
                stability_details_df["status"].eq(SimulationStatus.INSUFFICIENT_DATA.value).sum()
            )
            n_stab_not_estimable = int(
                stability_details_df["status"].eq(SimulationStatus.NOT_ESTIMABLE.value).sum()
            )
            n_stab_errors = int(
                stability_details_df["status"].eq(SimulationStatus.EXECUTION_ERROR.value).sum()
            )
            n_stab_contract = int(
                stability_details_df["status"].eq(SimulationStatus.INVALID_CONTRACT.value).sum()
            )
            mask_ok_s = stability_details_df["status"].eq(SimulationStatus.OK.value)
            mask_ci_s = mask_ok_s & stability_details_df["ci_available"].fillna(False).astype(bool)
            n_stab_ci = int(mask_ci_s.sum())

    if n_contract > 0:
        return (
            1,
            (
                f"AUDIT ÉCHOUÉ : {format_iso_ca_int(n_contract)} violation(s) de contrat "
                f"Monte Carlo détectée(s) sur {format_iso_ca_int(n_total)} cellules. "
                "L'interface V13.1 ne respecte pas le contrat formel attendu."
            ),
        )
    if n_stab_contract > 0:
        return (
            1,
            (
                f"AUDIT ÉCHOUÉ : {format_iso_ca_int(n_stab_contract)} violation(s) de "
                f"contrat détectée(s) lors de l'audit de stabilité. "
                "L'interface V13.1 ne respecte pas le contrat formel attendu."
            ),
        )
    if n_ok == 0:
        return (
            1,
            (
                f"AUDIT ÉCHOUÉ : aucun résultat nominalement valide sur "
                f"{format_iso_ca_int(n_total)} cellules Monte Carlo "
                f"({format_iso_ca_int(n_errors)} erreur(s), "
                f"{format_iso_ca_int(n_insufficient)} insuffisance(s), "
                f"{format_iso_ca_int(n_not_estimable)} non estimable(s))."
            ),
        )

    warnings: List[str] = []
    if stability_was_empty:
        warnings.append("audit de stabilité activé mais aucun résultat produit (tableau vide)")
    if n_insufficient > 0:
        warnings.append(f"{format_iso_ca_int(n_insufficient)} cellule(s) Monte Carlo en insuffisance de données")
    if n_not_estimable > 0:
        warnings.append(f"{format_iso_ca_int(n_not_estimable)} cellule(s) Monte Carlo non estimable(s)")
    if n_stab_insufficient > 0:
        warnings.append(f"{format_iso_ca_int(n_stab_insufficient)} cellule(s) stabilité en insuffisance de données")
    if n_stab_not_estimable > 0:
        warnings.append(f"{format_iso_ca_int(n_stab_not_estimable)} cellule(s) stabilité non estimable(s)")
    if n_errors > 0:
        warnings.append(f"{format_iso_ca_int(n_errors)} erreur(s) d'exécution Monte Carlo")
    if n_stab_errors > 0:
        warnings.append(f"{format_iso_ca_int(n_stab_errors)} erreur(s) d'exécution en stabilité")

    mc_metric_summaries: List[str] = []
    stab_metric_summaries: List[str] = []

    for metric_name in EFFECT_METRICS:
        sub_mc = details_df.loc[details_df["metric"] == metric_name]
        m_mc_ok_mask = sub_mc["status"].eq(SimulationStatus.OK.value)
        m_mc_ci_mask = m_mc_ok_mask & sub_mc["ci_available"].fillna(False).astype(bool)
        m_mc_ok = int(m_mc_ok_mask.sum())
        m_mc_ci = int(m_mc_ci_mask.sum())
        mc_metric_summaries.append(
            f"{metric_name}: {format_iso_ca_int(m_mc_ok)} OK / {format_iso_ca_int(m_mc_ci)} IC"
        )
        if m_mc_ok == 0:
            warnings.append(f"aucun résultat nominal Monte Carlo pour {metric_name}")
        elif m_mc_ci == 0:
            warnings.append(
                f"aucun intervalle de confiance disponible en Monte Carlo pour {metric_name}"
            )

        if n_stab_total > 0 and stability_details_df is not None:
            sub_st = stability_details_df.loc[stability_details_df["metric"] == metric_name]
            m_st_ok_mask = sub_st["status"].eq(SimulationStatus.OK.value)
            m_st_ci_mask = m_st_ok_mask & sub_st["ci_available"].fillna(False).astype(bool)
            m_st_ok = int(m_st_ok_mask.sum())
            m_st_ci = int(m_st_ci_mask.sum())
            stab_metric_summaries.append(
                f"{metric_name}: {format_iso_ca_int(m_st_ok)} OK / {format_iso_ca_int(m_st_ci)} IC"
            )
            if m_st_ok == 0:
                warnings.append(f"aucun résultat nominal en stabilité pour {metric_name}")
            elif m_st_ci == 0:
                warnings.append(
                    f"aucun intervalle de confiance disponible en stabilité pour {metric_name}"
                )

    base_parts = [
        f"{format_iso_ca_int(n_ok)} succès Monte Carlo ({'; '.join(mc_metric_summaries)})",
        f"{format_iso_ca_int(n_insufficient)} insuffisance(s) Monte Carlo",
        f"{format_iso_ca_int(n_not_estimable)} non estimable(s) Monte Carlo",
    ]
    if n_stab_total > 0:
        base_parts.append(
            f"{format_iso_ca_int(n_stab_ok)} succès stabilité ({'; '.join(stab_metric_summaries)})"
        )
        base_parts.append(f"{format_iso_ca_int(n_stab_insufficient)} insuffisance(s) stabilité")
        base_parts.append(f"{format_iso_ca_int(n_stab_not_estimable)} non estimable(s) stabilité")
    elif stability_was_empty:
        base_parts.append("0 résultat stabilité (tableau vide)")

    if warnings:
        return (
            0,
            "AUDIT ACHEVÉ AVEC AVERTISSEMENTS : "
            + ", ".join(base_parts)
            + ". Points d'attention : "
            + " | ".join(warnings)
            + ".",
        )

    return (
        0,
        "AUDIT ACHEVÉ AVEC SUCCÈS : "
        + ", ".join(base_parts)
        + ", 0 erreur, 0 violation de contrat.",
    )


# ==============================================================================
# POINT D'ENTRÉE PRINCIPAL
# ==============================================================================

def main() -> int:
    parser = parse_command_line_arguments()
    args = parser.parse_args()

    try:
        validate_input_parameters(args)
        validate_v13_runtime_environment()

        output_path = Path(args.output_dir)
        stability_enabled = not args.no_stability
        args.stability = stability_enabled

        workload = compute_protocol_workload(
            n_simulations=args.n_simulations,
            n_bootstrap=args.n_bootstrap,
            stability_enabled=stability_enabled,
            n_stability_datasets=args.stability_datasets,
            n_stability_seeds=args.stability_bootstrap_seeds,
        )
        workload.display_cli_summary()

        if (
            workload.aggregate_bootstrap_resamples > MAX_ESTIMATED_BOOTSTRAP_RESAMPLES
            and not args.force_large
        ):
            sys.stderr.write(
                "\n[SÉCURITÉ] Exécution bloquée par le garde-fou de volumétrie.\n"
                f"Configuration requise : "
                f"{format_iso_ca_int(workload.aggregate_bootstrap_resamples)} "
                f"rééchantillonnages bootstrap > "
                f"{format_iso_ca_int(MAX_ESTIMATED_BOOTSTRAP_RESAMPLES)}.\n"
                "Ajoutez --force-large pour exécuter explicitement cette charge.\n\n"
            )
            return 2

        sys.stdout.write("Lancement officiel de la campagne Monte Carlo...\n")
        sys.stdout.flush()

        details_df = execute_monte_carlo_campaign(args)
        summary_df = summarize_simulation_details(details_df)

        stability_details_df = None
        stability_dataset_summary_df = None
        stability_summary_df = None

        if stability_enabled:
            sys.stdout.write("\n" + "=" * 80 + "\n")
            sys.stdout.write("DÉBUT DE L'AUDIT DE STABILITÉ CONDITIONNELLE DU BOOTSTRAP\n")
            sys.stdout.write("=" * 80 + "\n")
            sys.stdout.flush()

            (
                stability_details_df,
                stability_dataset_summary_df,
                stability_summary_df,
            ) = execute_conditional_stability_audit(
                base_seed=args.seed,
                n_bootstrap=args.n_bootstrap,
                n_datasets=args.stability_datasets,
                n_bootstrap_seeds=args.stability_bootstrap_seeds,
            )

        exit_code, verdict_message = compute_audit_verdict(
            details_df, stability_details_df,
        )

        report_text = generate_comprehensive_audit_report(
            details_df=details_df,
            summary_df=summary_df,
            stability_summary_df=stability_summary_df,
            workload=workload,
            args=args,
            verdict_message=verdict_message,
            stability_details_df=stability_details_df,
        )

        write_complete_audit_artifacts(
            output_directory=output_path,
            file_prefix=args.prefix,
            details_df=details_df,
            summary_df=summary_df,
            stability_details_df=stability_details_df,
            stability_dataset_summary_df=stability_dataset_summary_df,
            stability_summary_df=stability_summary_df,
            report_text=report_text,
            write_detailed_csv=not args.no_details,
        )

        sys.stdout.write("\n" + "=" * 80 + "\n")
        sys.stdout.write(verdict_message + "\n")
        sys.stdout.write("=" * 80 + "\n")
        sys.stdout.write(f"Répertoire cible : {output_path.resolve()}\n")
        if not args.no_details:
            sys.stdout.write(f"  - Détails Monte Carlo       : {args.prefix}_details.csv\n")
        sys.stdout.write(f"  - Synthèse Monte Carlo      : {args.prefix}_summary.csv\n")
        if stability_enabled:
            sys.stdout.write(f"  - Détails Stabilité         : {args.prefix}_stability_details.csv\n")
            sys.stdout.write(f"  - Stabilité par dataset     : {args.prefix}_stability_dataset_summary.csv\n")
            sys.stdout.write(f"  - Synthèse Stabilité        : {args.prefix}_stability_summary.csv\n")
        sys.stdout.write(f"  - Rapport Scientifique      : {args.prefix}_report.txt\n")
        sys.stdout.write("=" * 80 + "\n\n")

        print(report_text)
        return exit_code

    except KeyboardInterrupt:
        sys.stderr.write("\n[INTERRUPTION] Audit interrompu par l'utilisateur.\n")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
