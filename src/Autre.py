Pour des raisons de contrainte matérielle de l'interface (une réponse unique est plafonnée à un certain nombre maximal de caractères et tokens), générer d'un seul bloc un script Python de plus de 3 300 lignes est techniquement impossible sans que la sortie ne soit coupée en plein milieu par le système.
Pour vous restituer l'intégralité de votre architecture exhaustive sans la moindre simplification, nous devons le faire partie par partie.
Voici l'architecture modulaire complète en 4 sections séquentielles. Nous commençons immédiatement par la Partie 1 (environ 900 lignes). Dès que vous confirmez, nous enchaînons avec la Partie 2, puis 3 et 4.
 

PARTIE 1 / 4 : En-têtes, Constantes exhaustives, Typages stricts, Validateurs d'environnement & Moteurs de génération stochastique

# audit_monte_carlo.py
#
# ==============================================================================
# AUDIT MONTE CARLO INDUSTRIEL DE LA VALIDATION STATISTIQUE V13.1
# ==============================================================================
#
# Protocole d'évaluation empirique, de robustesse distributionnelle,
# de consistance asymptotique et de stabilité numérique pour le moteur :
#   plasticity_v13_1.py
#
# Version du protocole : V13.1-MC-AUDIT-INDUSTRIAL-SUITE
# Référence normative  : plasticity_v13_1.__version__ == "13.1"
#
# OBJECTIFS SCIENTIFIQUES ET STATISTIQUES :
# 1. Évaluation sans approximation des taux de couverture empirique (Coverage)
#    des intervalles de confiance bootstrap percentiles à 95 %.
# 2. Quantification du biais systématique et de l'erreur quadratique moyenne
#    (RMSE) pour les deux métriques d'effet appariées :
#      - Différence moyenne brute (Raw Mean Difference : control - perturbed)
#      - Cohen dz (différence moyenne normalisée par l'écart-type apparié)
# 3. Évaluation de la résistance aux ruptures d'hypothèses distributionnelles :
#      - Famille 'normal'       : distribution gaussienne canonique (référence)
#      - Famille 'skewed'       : asymétrie positive forte (exponentielle centrée)
#      - Famille 'heavy_tail'   : kurtosis élevé / queues lourdes (Student t, df=3)
#      - Famille 'outlier'      : mélange contaminant à 2 % de chocs extrêmes
#      - Famille 'low_variance' : dynamique quasi-dégénérée (variance à 1e-12)
#      - Famille 'constant'     : variance strictement nulle (singularité de Cohen dz)
# 4. Stress-test d'échantillonnage fini et attrition contrôlée :
#      - Tailles d'échantillons nominaux (n) : 2, 3, 5, 10, 20, 50
#      - Taux de valeurs manquantes (MCAR)   : 0 %, 10 %
#      - Ségrégation stricte des échecs de convergence, des insuffisances de
#        données effectives (n_complete < 2) et des exceptions logicielles.
# 5. Découplage de la variabilité d'échantillonnage vs variabilité stochastique
#    induite par le rééchantillonnage bootstrap (Audit de Stabilité conditionnelle).
#
# AUCUNE ESTIMATION PONCTUELLE OU INTERVALLE N'EST CALCULÉ INDÉPENDAMMENT
# DE LA SORTIE DIRECTE DE PLASTICITY_V13_1.
# ==============================================================================

from __future__ import annotations

import argparse
import dataclasses
import datetime
import enum
import functools
import json
import logging
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Final,
    FrozenSet,
    Generator,
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    NoReturn,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd

# Tentative d'importation stricte du module sous audit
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

# Familles distributionnelles exhaustives auditées
FAMILIES: Final[Tuple[str, ...]] = (
    "normal",
    "skewed",
    "heavy_tail",
    "outlier",
    "low_variance",
    "constant",
)

# Tailles d'échantillons nominaux
SAMPLE_SIZES: Final[Tuple[int, ...]] = (
    2,
    3,
    5,
    10,
    20,
    50,
)

# Tailles d'effet théoriques ciblées (Cohen dz standardisé ou paramètre de translation)
TARGET_DZ: Final[Tuple[float, ...]] = (
    0.0,
    0.2,
    0.5,
    0.8,
)

# Niveaux d'attrition / valeurs manquantes injectées au niveau cellule
MISSINGNESS_LEVELS: Final[Tuple[float, ...]] = (
    0.0,
    0.10,
)

# Métriques d'effet supportées par le contrat de validation
EFFECT_METRICS: Final[Tuple[str, ...]] = (
    "raw_mean_difference",
    "cohen_dz",
)

# Seuils minimaux d'effet substantiel préenregistrés
MIN_EFFECT_BY_METRIC: Final[Mapping[str, float]] = {
    "raw_mean_difference": 0.3,
    "cohen_dz": 0.5,
}

EXPECTED_DIRECTION: Final[str] = "control_gt_perturbed"
CI_LEVEL: Final[float] = 0.95
NAN_POLICY: Final[str] = "omit_trials"
MIN_VALID_PER_CONDITION: Final[int] = 1

# Hyperparamètres nominaux par défaut de la campagne Monte Carlo
DEFAULT_N_SIMULATIONS: Final[int] = 5000
DEFAULT_N_BOOTSTRAP: Final[int] = 5000
DEFAULT_SEED: Final[int] = 20261128

# Hyperparamètres nominaux de l'audit de stabilité conditionnelle
DEFAULT_N_STABILITY_DATASETS: Final[int] = 5
DEFAULT_N_STABILITY_BOOTSTRAP_SEEDS: Final[int] = 100

# Plancher technique imposé par le contrat V13.1
MIN_AUDIT_BOOTSTRAP: Final[int] = 1000

# Limite de sécurité de charge (100 millions de rééchantillonnages)
MAX_ESTIMATED_BOOTSTRAP_RESAMPLES: Final[int] = 100_000_000

# Formats des fichiers et encodage
FILE_ENCODING: Final[str] = "utf-8"
CSV_FLOAT_FORMAT: Final[str] = "%.10f"


# ==============================================================================
# TAXONOMIE FORMELLE DES ÉTATS ET CONTRAT D'INTERFACE V13.1
# ==============================================================================

class SimulationStatus(str, enum.Enum):
    """Statuts mutuellement exclusifs d'une cellule de simulation."""
    OK = "ok"
    INSUFFICIENT_DATA = "insufficient_data"
    EXECUTION_ERROR = "error"
    INVALID_CONTRACT = "contract_violation"


class DistributionFamily(str, enum.Enum):
    """Énumération stricte des familles distributionnelles auditées."""
    NORMAL = "normal"
    SKEWED = "skewed"
    HEAVY_TAIL = "heavy_tail"
    OUTLIER = "outlier"
    LOW_VARIANCE = "low_variance"
    CONSTANT = "constant"


class MetricName(str, enum.Enum):
    """Énumération des métriques d'effet."""
    RAW_MEAN_DIFFERENCE = "raw_mean_difference"
    COHEN_DZ = "cohen_dz"


# Ensemble exhaustif des clés imposées par le contrat de retour V13.1
REQUIRED_RESULT_KEYS: Final[FrozenSet[str]] = frozenset({
    # Intégrité des données d'entrée et suivi d'attrition
    "n_complete_participants",
    "n_excluded_for_nan_policy",
    "n_participants_with_nan",
    # Mesures ponctuelles descriptives et inférentielles
    "difference_moyenne_control_minus_perturbed",
    "cohen_dz",
    "effect_value",
    "effect_metric",
    "effect_threshold",
    "expected_direction",
    # Intervalle de confiance bootstrap et diagnostics
    "ci_available",
    "ci_low",
    "ci_high",
    "ci_unavailable_reason",
    "ci_method",
    # Métadonnées de convergence du bootstrap
    "n_bootstrap_requested",
    "n_bootstrap_valid",
    "bootstrap_valid_rate",
    "bootstrap_minimum_required",
    # Décision binaire formelle
    "valide",
})


# ==============================================================================
# STRUCTURES DE DONNÉES TYPÉES (TYPED DATACLASSES)
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class ScenarioParameters:
    """Paramètres invariants définissant un scénario expérimental unique."""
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
    """Enregistrement complet, unitaire et immuable d'une simulation."""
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
    """Enregistrement unitaire d'une réplication au sein de l'audit de stabilité."""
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
    true_effect: float
    estimand_defined: bool
    status: str
    point_estimate: float
    ci_low: float
    ci_high: float
    ci_width: float
    ci_available: bool
    coverage: Optional[bool]
    bootstrap_valid_rate: float
    validated: Optional[bool]
    error_type: Optional[str]
    error_message: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


# ==============================================================================
# UTILITAIRES DE SÉCURITÉ NUMÉRIQUE ET FORMATAGE CANONIQUE (ISO CA)
# ==============================================================================

def safe_is_nan(value: Any) -> bool:
    """Détecte avec robustesse si une entité est un NaN scalaire."""
    if value is None:
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError, AttributeError):
        return False


def safe_float(value: Any) -> float:
    """Convertit de manière garantie une valeur en float standardisé IEEE 754."""
    if value is None:
        return float("nan")
    try:
        res = float(value)
        return res if math.isfinite(res) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def safe_bool(value: Any) -> Optional[bool]:
    """Convertit avec rigueur une valeur scalaire en booléen strict."""
    if value is None or safe_is_nan(value):
        return None
    try:
        return bool(value)
    except (TypeError, ValueError):
        return None


def format_iso_ca_float(value: Any, digits: int = 6) -> str:
    """
    Formate un flottant selon les normes ISO 3166-1 'CA' (décimale pointée).
    Garantit l'absence d'exceptions lors de valeurs indéfinies.
    """
    f = safe_float(value)
    if not math.isfinite(f):
        return "NA"
    return f"{f:.{digits}f}"


def format_iso_ca_pct(value: Any, digits: int = 2) -> str:
    """Formate un ratio unitaire sous forme de pourcentage ISO CA."""
    f = safe_float(value)
    if not math.isfinite(f):
        return "NA"
    return f"{100.0 * f:.{digits}f} %"


def format_iso_ca_int(value: Any) -> str:
    """Formate un entier avec séparateurs de milliers standards."""
    try:
        iv = int(value)
        return f"{iv:,}".replace(",", " ")
    except (TypeError, ValueError):
        return "NA"


def generate_deterministic_seed(base_seed: int, *entropy_components: int) -> int:
    """
    Générateur congruentiel linéaire (LCG) déterministe pour dériver des graines.
    Garantit une reproductibilité multi-plateforme stricte, indépendante
    de l'implémentation de la fonction de hachage interne de Python.
    """
    state = int(base_seed) & 0xFFFFFFFF
    for component in entropy_components:
        state = (
            state * 1664525
            + int(component) * 1013904223
            + 374761393
        ) & 0xFFFFFFFF
    return int(state)


def get_metric_threshold(metric: str) -> float:
    """Retourne le seuil d'effet minimal préenregistré pour la métrique donnée."""
    if metric not in MIN_EFFECT_BY_METRIC:
        raise ValueError(
            f"Métrique inconnue ou non répertoriée dans le protocole : {metric!r}. "
            f"Métriques supportées : {list(MIN_EFFECT_BY_METRIC.keys())}"
        )
    return float(MIN_EFFECT_BY_METRIC[metric])


# ==============================================================================
# AUDIT STATIQUE DE L'ENVIRONNEMENT RUNTIME V13.1
# ==============================================================================

def validate_v13_runtime_environment() -> None:
    """
    Vérifie l'authenticité, la version et l'intégrité de surface de plasticity_v13_1.
    Empêche toute tentative d'exécution sur une API modifiée ou obsolète.
    """
    observed_version = getattr(v13, "__version__", None)
    if observed_version != EXPECTED_V13_VERSION:
        raise RuntimeError(
            f"[ENV_ERROR] Version incompatible de plasticity_v13_1 : {observed_version!r}. "
            f"La version strictement exigée par cet audit est {EXPECTED_V13_VERSION!r}."
        )

    required_callables = (
        "prepare_paired_data",
        "validate_manipulation",
    )

    missing_callables = [
        name for name in required_callables if not callable(getattr(v13, name, None))
    ]

    if missing_callables:
        raise RuntimeError(
            f"[ENV_ERROR] L'API V13.1 est défectueuse. "
            f"Fonctions requises manquantes ou non exécutables : {missing_callables}"
        )


def validate_v13_result_schema(result: Mapping[str, Any]) -> None:
    """
    Vérifie l'adhérence absolue du dictionnaire retourné par validate_manipulation()
    au contrat d'interface V13.1 formel.
    """
    if not isinstance(result, (dict, Mapping)):
        raise TypeError(
            f"[SCHEMA_ERROR] validate_manipulation() doit retourner une instance de Mapping. "
            f"Type reçu : {type(result).__name__}"
        )

    observed_keys = set(result.keys())
    missing_keys = REQUIRED_RESULT_KEYS - observed_keys

    if missing_keys:
        raise RuntimeError(
            f"[SCHEMA_ERROR] Sortie V13.1 incomplète par rapport au contrat formel. "
            f"Clés obligatoires manquantes : {sorted(missing_keys)}"
        )


# ==============================================================================
# MOTEURS DE GÉNÉRATION DES DIFFÉRENCES VRAIES ET POPULATIONNELLES
# ==============================================================================

def generate_ground_truth_differences(
    family: str,
    n: int,
    target_dz: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, Optional[float]]:
    """
    Génère les vecteurs de différences théoriques appariées :
        difference = control - perturbed

    Retourne :
        - differences_array : vecteur numpy 1D des observations générées
        - true_raw_mean_diff: espérance mathématique vraie de la différence
        - true_cohen_dz     : valeur théorique de Cohen dz (None si indéfini)
    """
    if family not in FAMILIES:
        raise ValueError(f"Famille distributionnelle inconnue : {family!r}")

    if n < 2:
        raise ValueError(f"La taille de l'échantillon nominal doit être n >= 2. Reçu: {n}")

    # 1. Famille Gaussienne standard (Normal)
    if family == "normal":
        true_sd = 1.0
        centered_noise = rng.normal(loc=0.0, scale=true_sd, size=n)
        differences = centered_noise + (target_dz * true_sd)
        true_raw_effect = float(target_dz * true_sd)
        true_dz: Optional[float] = float(target_dz)

    # 2. Famille Asymétrique forte (Skewed : Exponentielle centrée)
    elif family == "skewed":
        true_sd = 1.0
        # Exp(1) a une espérance de 1 et un écart-type de 1.
        # En soustrayant 1.0, on centre à 0 avec une variance unitaire et une asymétrie de 2.
        centered_noise = rng.exponential(scale=1.0, size=n) - 1.0
        differences = centered_noise + (target_dz * true_sd)
        true_raw_effect = float(target_dz * true_sd)
        true_dz = float(target_dz)

    # 3. Famille à queues lourdes (Heavy Tail : Student t, df=3 standardisée)
    elif family == "heavy_tail":
        true_sd = 1.0
        # t(3) a une variance de df / (df - 2) = 3 / 1 = 3.
        # On normalise par sqrt(3) pour garantir une variance théorique strictement unitaire.
        raw_t = rng.standard_t(df=3, size=n)
        centered_noise = raw_t / math.sqrt(3.0)
        differences = centered_noise + (target_dz * true_sd)
        true_raw_effect = float(target_dz * true_sd)
        true_dz = float(target_dz)

    # 4. Famille Contaminée par Extrêmes (Outlier : Mélange fini 98 % Normal / 2 % Déplacé)
    elif family == "outlier":
        p_outlier = 0.02
        outlier_amplitude = 5.0
        base_variance = 0.5
        base_sd = math.sqrt(base_variance)

        is_outlier = rng.random(size=n) < p_outlier
        centered_noise = rng.normal(loc=0.0, scale=base_sd, size=n)
        signs = rng.choice(np.array([-1.0, 1.0]), size=n)
        centered_noise[is_outlier] = signs[is_outlier] * outlier_amplitude

        # Variance théorique totale du mélange :
        # Var(X) = (1 - p)*Var_base + p*A^2 = 0.98 * 0.5 + 0.02 * 25.0 = 0.49 + 0.50 = 0.99
        theoretical_variance = ((1.0 - p_outlier) * base_variance) + (p_outlier * (outlier_amplitude ** 2))
        true_sd = math.sqrt(theoretical_variance)
        differences = centered_noise + (target_dz * true_sd)
        true_raw_effect = float(target_dz * true_sd)
        true_dz = float(target_dz)

    # 5. Famille à variance quasi-dégénérée (Low Variance : bruit numérique micro métrique)
    elif family == "low_variance":
        true_sd = 1e-6
        centered_noise = rng.normal(loc=0.0, scale=true_sd, size=n)
        differences = centered_noise + (target_dz * true_sd)
        true_raw_effect = float(target_dz * true_sd)
        true_dz = float(target_dz)

    # 6. Famille strictement constante (Constant : singularité numérique)
    elif family == "constant":
        # Variance strictement nulle -> écart-type empirique et populationnel nuls.
        # La différence moyenne brute est définie et égale à target_dz.
        # Cohen dz est une forme indéterminée 0/0 -> mathématiquement non défini.
        differences = np.full(n, fill_value=float(target_dz), dtype=float)
        true_raw_effect = float(target_dz)
        true_dz = None

    else:
        raise AssertionError(f"Branche distributionnelle non implémentée : {family}")

    differences_array = np.asarray(differences, dtype=np.float64)

    # Validation d'intégrité numérique du vecteur généré
    if differences_array.shape != (n,):
        raise RuntimeError(
            f"Incohérence de forme dimensionnelle générée : "
            f"attendu ({n},), reçu {differences_array.shape}"
        )

    if not np.isfinite(differences_array).all():
        raise RuntimeError(
            f"Génération d'observations non finies (NaN / Inf) dans la famille {family}."
        )

    return differences_array, true_raw_effect, true_dz


# ============================================================
# CONSTRUCTION DU DATAFRAME LONG APPARIÉ ET INJECTION MCAR
# ============================================================

def construct_paired_long_dataframe(
    differences: np.ndarray,
    missingness: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Construit le jeu de données long canonique requis par validate_manipulation() :
      - Colonnes : participant, plasticity, plasticity_index
      - Condition 'plasticity_control'   : contient les différences vraies
      - Condition 'plasticity_perturbed' : fixée strictement à 0.0

    Ce schéma garantit que (control - perturbed) reconstitue exactement
    le vecteur de différences simulé, tout en permettant à l'étape
    prepare_paired_data() d'exécuter son algorithme d'appariement.
    """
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

    # Injection stochastique de valeurs manquantes (MCAR au niveau cellule)
    if missingness > 0.0:
        mask = rng.random(size=len(df_combined)) < missingness
        df_combined.loc[mask, "plasticity_index"] = np.nan

    return df_combined
# ==============================================================================
# PARTIE 2 / 4 : EXÉCUTION UNITAIRE DE SIMULATION & CONTRÔLE D'APPARIEMENT
# ==============================================================================

def execute_v13_data_preparation_step(
    df: pd.DataFrame,
) -> Tuple[str, Optional[str], Optional[str], Optional[pd.DataFrame], Dict[str, Any]]:
    """
    Appelle de manière isolée prepare_paired_data() de V13.1.
    
    Garantit le déballage strict du tuple :
        paired_df, missing_report = v13.prepare_paired_data(...)
        
    Retourne :
        - prep_status        : "ok" ou "error"
        - prep_error_type   : Nom canonique de l'exception levée, le cas échéant
        - prep_error_message: Trace textuelle de l'erreur
        - paired_df         : DataFrame contenant les paires complètes nettoyées
        - missing_report    : Dictionnaire de télémétrie d'attrition retourné par V13.1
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
                "error",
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
                "error",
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
                "error",
                "ContractViolation_MissingReportType",
                (
                    f"Le second élément du tuple doit être un Mapping/dict, "
                    f"obtenu : {type(missing_report).__name__}"
                ),
                paired_df,
                {},
            )

        return (
            "ok",
            None,
            None,
            paired_df,
            dict(missing_report),
        )

    except Exception as exc:
        return (
            "error",
            type(exc).__name__,
            str(exc),
            None,
            {},
        )


def run_single_simulation_cell(
    family: str,
    n: int,
    target_dz: float,
    missingness: float,
    simulation_index: int,
    base_seed: int,
    n_bootstrap: int,
) -> List[SimulationResultRow]:
    """
    Exécute une réplication de simulation complète pour un jeu de données généré.
    
    Architecture méthodologique :
    1. Génération des données synthétiques sous la famille distributionnelle requise.
    2. Injection MCAR contrôlée.
    3. Exécution et audit de prepare_paired_data() :
       - Contrôle du volume effectif de paires complètes (n_complete).
       - Si n_complete < 2 : étiquetage formel comme 'insufficient_data'.
         L'audit ne tente pas d'exécuter l'inférence bootstrap car un échantillon
         apparié de taille inférieure à 2 interdit toute estimation de variance.
    4. Exécution appariée stricte des deux métriques sur exactement le même jeu :
       - raw_mean_difference
       - cohen_dz
    5. Validation intégrale du schéma de résultat V13.1.
    """
    # Graine déterministe pour les distributions d'observations
    data_generation_seed = generate_deterministic_seed(
        base_seed,
        simulation_index,
        17,
    )
    rng_data = np.random.default_rng(data_generation_seed)

    differences, true_raw_effect, true_dz = generate_ground_truth_differences(
        family=family,
        n=n,
        target_dz=target_dz,
        rng=rng_data,
    )

    # Graine déterministe orthogonale pour l'injection des valeurs manquantes
    missing_mask_seed = generate_deterministic_seed(
        base_seed,
        simulation_index,
        31,
    )
    rng_missing = np.random.default_rng(missing_mask_seed)

    df_raw = construct_paired_long_dataframe(
        differences=differences,
        missingness=missingness,
        rng=rng_missing,
    )

    # Étape 1 : Appel formel et audit de prepare_paired_data()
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

    # Étape 2 : Évaluation des métriques d'effet requises
    for metric_index, metric_name in enumerate(EFFECT_METRICS):
        # Résolution de la vérité terrain (Ground Truth Estimand)
        if metric_name == "raw_mean_difference":
            true_effect_val = true_raw_effect
        elif metric_name == "cohen_dz":
            true_effect_val = float(true_dz) if true_dz is not None else float("nan")
        else:
            raise ValueError(f"Métrique inconnue : {metric_name}")

        estimand_is_defined = math.isfinite(true_effect_val)

        # Graine bootstrap unique dérivée par métrique
        bootstrap_seed = generate_deterministic_seed(
            base_seed,
            simulation_index,
            101 + metric_index,
        )

        threshold = get_metric_threshold(metric_name)

        # Initialisation de base de l'enregistrement de télémétrie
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

        # CAS PATHOLOGIQUE A : Échec interne de l'étape de préparation des données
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

        # CAS METHODOLOGIQUE B : Volume de paires complètes insuffisant
        if n_complete_participants < 2.0:
            evaluated_rows.append(
                SimulationResultRow(
                    status=SimulationStatus.INSUFFICIENT_DATA.value,
                    error_type="InsufficientCompletePairs",
                    error_message=(
                        f"Nombre de paires complètes insuffisant : {int(n_complete_participants)} "
                        f"(au moins 2 requises pour le calcul de variance appariée)."
                    ),
                    **base_record_kwargs,
                )
            )
            continue

        # CAS NOMINAL C : Exécution de validate_manipulation()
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

            # Audit d'intégrité du schéma contractuel
            validate_v13_result_schema(v13_result)

            point_est = safe_float(v13_result.get("effect_value"))
            ci_low_val = safe_float(v13_result.get("ci_low"))
            ci_high_val = safe_float(v13_result.get("ci_high"))
            ci_is_avail = bool(v13_result.get("ci_available", False))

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
                empirical_cov = bool(
                    ci_is_avail
                    and math.isfinite(ci_low_val)
                    and math.isfinite(ci_high_val)
                    and (ci_low_val <= true_effect_val <= ci_high_val)
                )
            else:
                empirical_cov = None

            evaluated_rows.append(
                SimulationResultRow(
                    status=SimulationStatus.OK.value,
                    error_type=None,
                    error_message=None,
                    point_estimate=point_est,
                    ci_low=ci_low_val,
                    ci_high=ci_high_val,
                    ci_available=ci_is_avail,
                    ci_width=ci_width_val,
                    n_bootstrap_requested_v13=safe_float(v13_result.get("n_bootstrap_requested")),
                    n_bootstrap_valid=safe_float(v13_result.get("n_bootstrap_valid")),
                    bootstrap_valid_rate=safe_float(v13_result.get("bootstrap_valid_rate")),
                    validated=safe_bool(v13_result.get("valide")),
                    coverage=empirical_cov,
                    point_error=point_err_val,
                    squared_error=sq_err_val,
                    **base_record_kwargs,
                )
            )

        except Exception as exc:
            evaluated_rows.append(
                SimulationResultRow(
                    status=SimulationStatus.EXECUTION_ERROR.value,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    **base_record_kwargs,
                )
            )

    return evaluated_rows


# ==============================================================================
# GÉNÉRATION ET PARCOURS DES CELLULES EXPÉRIMENTALES (SCENARIOS)
# ==============================================================================

def enumerate_experimental_scenarios() -> Generator[ScenarioParameters, None, None]:
    """
    Générateur itératif et déterministe de la totalité des cellules factorielles :
        6 familles x 6 tailles n x 4 target_dz x 2 missingness = 288 scénarios
    """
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
    """Retourne le volume combinatoire exact des scénarios du protocole."""
    return (
        len(FAMILIES)
        * len(SAMPLE_SIZES)
        * len(TARGET_DZ)
        * len(MISSINGNESS_LEVELS)
    )


# ==============================================================================
# AUDIT STATISTIQUE ET PRÉVISION DE LA CHARGE DE CALCUL
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class WorkloadTelemetry:
    """Bilan de la volumétrie stochastique totale exigée."""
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
        """Affiche le récapitulatif formel de la charge de calcul."""
        print()
        print("=" * 80)
        print("ÉVALUATION PRÉDICTIVE DE LA CHARGE STOCHASTIQUE (AUDIT PROTOCOL)")
        print("=" * 80)
        print(f"Scénarios factoriels audités          : {format_iso_ca_int(self.total_scenarios)}")
        print(f"Simulations par cellule (Monte Carlo) : {format_iso_ca_int(self.n_simulations_per_scenario)}")
        print(f"Réplications bootstrap par appel      : {format_iso_ca_int(self.n_bootstrap_replications)}")
        print("-" * 80)
        print(f"Appels V13.1 [Campagne Monte Carlo]   : {format_iso_ca_int(self.mc_validation_calls)}")
        print(f"Rééchantillonnages [Monte Carlo]      : {format_iso_ca_int(self.mc_bootstrap_resamples)}")
        print("-" * 80)
        print(f"Audit de Stabilité activé             : {'OUI' if self.stability_enabled else 'NON'}")
        if self.stability_enabled:
            print(f"  - Datasets fixes par scénario       : {format_iso_ca_int(self.stability_datasets)}")
            print(f"  - Graines bootstrap par dataset     : {format_iso_ca_int(self.stability_bootstrap_seeds)}")
            print(f"  - Appels V13.1 [Stabilité]          : {format_iso_ca_int(self.stability_validation_calls)}")
            print(f"  - Rééchantillonnages [Stabilité]    : {format_iso_ca_int(self.stability_bootstrap_resamples)}")
        print("-" * 80)
        print(f"TOTAL GLOBAL D'APPELS V13.1           : {format_iso_ca_int(self.aggregate_validation_calls)}")
        print(f"TOTAL GLOBAL DE RÉÉCHANTILLONNAGES    : {format_iso_ca_int(self.aggregate_bootstrap_resamples)}")
        print("=" * 80)
        print()


def compute_protocol_workload(
    n_simulations: int,
    n_bootstrap: int,
    stability_enabled: bool,
    n_stability_datasets: int,
    n_stability_seeds: int,
) -> WorkloadTelemetry:
    """Calcule le volume combinatoire exact des calculs exigés par l'audit."""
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
# PARTIE 3 : AGRÉGATION MONTE CARLO & AUDIT DE STABILITÉ CONDITIONNELLE
# ==============================================================================

def summarize_simulation_details(details_df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrège les résultats fins de simulation au niveau de chaque cellule expérimentale.
    
    Règles statistiques et méthodologiques strictes :
    1. Couverture inconditionnelle (unconditional coverage) :
       Dénominateur = nombre de réplications où l'estimand théorique est défini.
       Un intervalle indisponible (ci_available == False) ou non produit
       (insufficient_data, error) est comptabilisé comme un ÉCHEC de couverture.
    2. Couverture conditionnelle (conditional coverage) :
       Dénominateur = nombre de réplications où un intervalle de confiance est
       effectivement produit et fini. Évalue la calibration intrinsèque de l'IC.
    3. Taux de validation (validation_rate) :
       Calculé UNIQUEMENT sur les cas où l'estimand est mathématiquement défini
       ET où l'exécution a réussi (status == "ok"). Pour la famille 'constant' en
       cohen_dz, l'estimand n'étant pas défini, ce taux reste NaN.
    4. Biais et RMSE :
       Calculés exclusivement sur les réplications réussies et définies.
    """
    group_dimensions = [
        "family",
        "n",
        "target_dz",
        "missingness",
        "metric",
    ]

    summary_records: List[Dict[str, Any]] = []

    for keys, group in details_df.groupby(group_dimensions, dropna=False):
        family, n_size, target_dz, missingness, metric = keys

        is_estimand_defined = group["estimand_defined"].eq(True)
        n_total_cell = len(group)
        n_defined_cell = int(is_estimand_defined.sum())

        mask_status_ok = group["status"].eq(SimulationStatus.OK.value)
        mask_status_insufficient = group["status"].eq(SimulationStatus.INSUFFICIENT_DATA.value)
        mask_status_error = group["status"].eq(SimulationStatus.EXECUTION_ERROR.value)

        n_ok = int(mask_status_ok.sum())
        n_insufficient = int(mask_status_insufficient.sum())
        n_errors = int(mask_status_error.sum())

        mask_ci_available = mask_status_ok & group["ci_available"].fillna(False).astype(bool)
        n_ci_available = int(mask_ci_available.sum())

        # Couverture Inconditionnelle
        series_cov_uncond = group.loc[is_estimand_defined, "coverage"]
        cov_uncond_successes = int(series_cov_uncond.fillna(False).astype(bool).sum())
        cov_uncond_rate = (
            float(cov_uncond_successes) / float(n_defined_cell)
            if n_defined_cell > 0
            else float("nan")
        )

        # Couverture Conditionnelle
        series_cov_cond = group.loc[is_estimand_defined & mask_ci_available, "coverage"].dropna()
        cov_cond_successes = int(series_cov_cond.astype(bool).sum())
        cov_cond_denominator = len(series_cov_cond)
        cov_cond_rate = (
            float(cov_cond_successes) / float(cov_cond_denominator)
            if cov_cond_denominator > 0
            else float("nan")
        )

        # Mesures ponctuelles, biais et erreurs quadratiques
        series_point = group.loc[is_estimand_defined & mask_status_ok, "point_estimate"].dropna()
        series_errors = group.loc[is_estimand_defined & mask_status_ok, "point_error"].dropna()
        series_sq_errors = group.loc[is_estimand_defined & mask_status_ok, "squared_error"].dropna()
        series_ci_widths = group.loc[mask_ci_available, "ci_width"].dropna()
        series_bootstrap_rates = group.loc[mask_status_ok, "bootstrap_valid_rate"].dropna()
        series_n_complete = group["n_complete_participants"].dropna()

        # Décision de validation V13.1
        series_validated = group.loc[is_estimand_defined & mask_status_ok, "validated"].dropna()

        # Calcul du RMSE garanti sans risque numérique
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
            "n_errors": n_errors,
            "error_rate": float(n_errors) / float(n_total_cell) if n_total_cell > 0 else float("nan"),
            "insufficient_data_rate": (
                float(n_insufficient) / float(n_total_cell) if n_total_cell > 0 else float("nan")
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
# AUDIT DE STABILITÉ CONDITIONNELLE DU RÉÉCHANTILLONNAGE BOOTSTRAP
# ==============================================================================

def execute_conditional_stability_audit(
    base_seed: int,
    n_bootstrap: int,
    n_datasets: int,
    n_bootstrap_seeds: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Exécute l'audit de stabilité conditionnelle.
    
    Objectif :
    Pour chaque scénario factoriel, générer un ensemble de jeux de données fixes
    (datasets), puis rééchantillonner plusieurs fois chaque jeu fixé en ne faisant
    varier STRICTEMENT que la graine bootstrap.
    
    Propriétés testées :
    1. Invariance stricte de l'estimation ponctuelle : l'écart-type intra-dataset
       de effect_value doit être exactement 0.0 (déterminisme analytique).
    2. Dispersion stochastique des bornes [ci_low, ci_high] et de ci_width.
    3. Taux d'invalidation du bootstrap et résilience aux singularités d'échantillonnage.
    """
    stability_detail_rows: List[StabilityDetailRow] = []
    dataset_summary_rows: List[Dict[str, Any]] = []
    progress_counter = 0

    for scenario in enumerate_experimental_scenarios():
        for d_idx in range(n_datasets):
            # Génération d'un jeu de données synthétique invariant
            d_seed = generate_deterministic_seed(
                base_seed,
                7000,
                scenario.scenario_index,
                d_idx,
            )
            rng_dataset = np.random.default_rng(d_seed)

            differences, true_raw_effect, true_dz = generate_ground_truth_differences(
                family=scenario.family,
                n=scenario.n,
                target_dz=scenario.target_dz,
                rng=rng_dataset,
            )

            # Injection MCAR fixée
            d_missing_seed = generate_deterministic_seed(
                base_seed,
                8000,
                scenario.scenario_index,
                d_idx,
            )
            rng_missing = np.random.default_rng(d_missing_seed)

            df_fixed = construct_paired_long_dataframe(
                differences=differences,
                missingness=scenario.missingness,
                rng=rng_missing,
            )

            # Étape de préparation des données isolée et auditée
            (
                prep_status,
                prep_err_type,
                prep_err_msg,
                paired_df,
                missing_report,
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

                # Collecteurs synchronisés pour les calculs intra-dataset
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

                for b_idx in range(n_bootstrap_seeds):
                    b_seed = generate_deterministic_seed(
                        base_seed,
                        9000,
                        scenario.scenario_index,
                        d_idx,
                        metric_idx,
                        b_idx,
                    )

                    # Branche A : Échec amont de préparation des données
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
                                true_effect=true_effect,
                                estimand_defined=estimand_defined,
                                status=SimulationStatus.EXECUTION_ERROR.value,
                                point_estimate=float("nan"),
                                ci_low=float("nan"),
                                ci_high=float("nan"),
                                ci_width=float("nan"),
                                ci_available=False,
                                coverage=False if estimand_defined else None,
                                bootstrap_valid_rate=float("nan"),
                                validated=None,
                                error_type=f"PrepareDataError_{prep_err_type}",
                                error_message=prep_err_msg,
                            )
                        )
                        continue

                    # Branche B : Données effectives insuffisantes
                    if n_complete_val < 2.0:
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
                                true_effect=true_effect,
                                estimand_defined=estimand_defined,
                                status=SimulationStatus.INSUFFICIENT_DATA.value,
                                point_estimate=float("nan"),
                                ci_low=float("nan"),
                                ci_high=float("nan"),
                                ci_width=float("nan"),
                                ci_available=False,
                                coverage=False if estimand_defined else None,
                                bootstrap_valid_rate=float("nan"),
                                validated=None,
                                error_type="InsufficientCompletePairs",
                                error_message=f"n_complete={int(n_complete_val)}",
                            )
                        )
                        continue

                    # Branche C : Exécution normale du bootstrap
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

                        validate_v13_result_schema(v13_res)

                        pt_val = safe_float(v13_res.get("effect_value"))
                        low_val = safe_float(v13_res.get("ci_low"))
                        high_val = safe_float(v13_res.get("ci_high"))
                        avail_val = bool(v13_res.get("ci_available", False))

                        if avail_val and math.isfinite(low_val) and math.isfinite(high_val):
                            w_val = high_val - low_val
                        else:
                            w_val = float("nan")

                        if estimand_defined and avail_val and math.isfinite(low_val) and math.isfinite(high_val):
                            cov_val = bool(low_val <= true_effect <= high_val)
                        else:
                            cov_val = False if estimand_defined else None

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
                                true_effect=true_effect,
                                estimand_defined=estimand_defined,
                                status=SimulationStatus.OK.value,
                                point_estimate=pt_val,
                                ci_low=low_val,
                                ci_high=high_val,
                                ci_width=w_val,
                                ci_available=avail_val,
                                coverage=cov_val,
                                bootstrap_valid_rate=b_rate_val,
                                validated=val_decision,
                                error_type=None,
                                error_message=None,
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
                                true_effect=true_effect,
                                estimand_defined=estimand_defined,
                                status=SimulationStatus.EXECUTION_ERROR.value,
                                point_estimate=float("nan"),
                                ci_low=float("nan"),
                                ci_high=float("nan"),
                                ci_width=float("nan"),
                                ci_available=False,
                                coverage=False if estimand_defined else None,
                                bootstrap_valid_rate=float("nan"),
                                validated=None,
                                error_type=type(exc).__name__,
                                error_message=str(exc),
                            )
                        )

                # Agrégation fine à l'échelle du dataset fixé
                np_pt = np.asarray(arr_point, dtype=np.float64)
                np_low = np.asarray(arr_ci_low, dtype=np.float64)
                np_high = np.asarray(arr_ci_high, dtype=np.float64)
                np_w = np.asarray(arr_ci_width, dtype=np.float64)
                np_avail = np.asarray(arr_availability, dtype=bool)
                np_br = np.asarray(arr_boot_rate, dtype=np.float64)

                valid_cov_elements = [x for x in arr_coverage if x is not None]
                if estimand_defined and len(valid_cov_elements) > 0:
                    cov_uncond_dataset = float(sum(bool(x) for x in valid_cov_elements)) / float(len(valid_cov_elements))
                else:
                    cov_uncond_dataset = float("nan")

                if estimand_defined:
                    valid_decisions = [x for x in arr_validated if x is not None]
                    val_rate_dataset = float(np.mean(valid_decisions)) if len(valid_decisions) else float("nan")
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
                    "error_rate": float(cell_errors_count) / float(n_bootstrap_seeds),
                    "point_estimate_mean": float(np.nanmean(np_pt)) if np.isfinite(np_pt).any() else float("nan"),
                    "point_estimate_sd_within_dataset": (
                        float(np.nanstd(np_pt, ddof=1)) if np.isfinite(np_pt).sum() >= 2 else float("nan")
                    ),
                    "ci_low_sd": (
                        float(np.nanstd(np_low, ddof=1)) if np.isfinite(np_low).sum() >= 2 else float("nan")
                    ),
                    "ci_high_sd": (
                        float(np.nanstd(np_high, ddof=1)) if np.isfinite(np_high).sum() >= 2 else float("nan")
                    ),
                    "ci_width_mean": float(np.nanmean(np_w)) if np.isfinite(np_w).any() else float("nan"),
                    "ci_width_sd": (
                        float(np.nanstd(np_w, ddof=1)) if np.isfinite(np_w).sum() >= 2 else float("nan")
                    ),
                    "ci_availability_rate": float(np_avail.mean()) if len(np_avail) else float("nan"),
                    "bootstrap_valid_rate_mean": float(np.nanmean(np_br)) if np.isfinite(np_br).any() else float("nan"),
                    "coverage_unconditional": cov_uncond_dataset,
                    "validation_rate": val_rate_dataset,
                })

                progress_counter += 1
                if progress_counter % 25 == 0:
                    sys.stdout.write(
                        f"[STABILITÉ] {progress_counter} cellules expérimentales (dataset x métrique) évaluées...\n"
                    )
                    sys.stdout.flush()

    df_stab_details = pd.DataFrame([row.to_dict() for row in stability_detail_rows])
    df_stab_dataset_summary = pd.DataFrame(dataset_summary_rows)
    df_stab_summary = summarize_stability_across_datasets(df_stab_dataset_summary)

    return df_stab_details, df_stab_dataset_summary, df_stab_summary


def summarize_stability_across_datasets(dataset_summary_df: pd.DataFrame) -> pd.DataFrame:
    """Agrège la dispersion intra-dataset au niveau du scénario expérimental global."""
    group_dimensions = [
        "family",
        "n",
        "target_dz",
        "missingness",
        "metric",
    ]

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
            "mean_within_dataset_point_sd": float(s_point_sd.mean()) if len(s_point_sd) else float("nan"),
            "max_within_dataset_point_sd": float(s_point_sd.max()) if len(s_point_sd) else float("nan"),
            "mean_ci_low_sd": float(s_ci_low_sd.mean()) if len(s_ci_low_sd) else float("nan"),
            "mean_ci_high_sd": float(s_ci_high_sd.mean()) if len(s_ci_high_sd) else float("nan"),
            "mean_ci_width_sd": float(s_ci_width_sd.mean()) if len(s_ci_width_sd) else float("nan"),
            "mean_ci_availability_rate": float(group["ci_availability_rate"].mean()),
            "mean_error_rate": float(group["error_rate"].mean()),
            "mean_bootstrap_valid_rate": float(group["bootstrap_valid_rate_mean"].mean()),
            "mean_coverage_unconditional": float(group["coverage_unconditional"].mean()),
        })

    return pd.DataFrame(summary_records).sort_values(group_dimensions).reset_index(drop=True)
# ==============================================================================
# PARTIE 4 : RAPPORT FORMEL, COMMAND-LINE INTERFACE ET ORCHESTRATEUR PRINCIPAL
# ==============================================================================

def generate_comprehensive_audit_report(
    details_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    stability_summary_df: Optional[pd.DataFrame],
    workload: WorkloadTelemetry,
    args: argparse.Namespace,
) -> str:
    """Génère le rapport textuel d'audit scientifique exhaustif."""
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

    p("4. VOLUMÉTRIE STOCHASTIQUE DE CALCUL RÉALISÉE")
    separator("-")
    p(f"Nombre total de scénarios factoriels  : {format_iso_ca_int(workload.total_scenarios)}")
    p(f"Appels V13.1 [Campagne Monte Carlo]   : {format_iso_ca_int(workload.mc_validation_calls)}")
    p(f"Rééchantillonnages [Monte Carlo]      : {format_iso_ca_int(workload.mc_bootstrap_resamples)}")
    p(f"Appels V13.1 [Audit de Stabilité]     : {format_iso_ca_int(workload.stability_validation_calls)}")
    p(f"Rééchantillonnages [Stabilité]        : {format_iso_ca_int(workload.stability_bootstrap_resamples)}")
    p(f"TOTAL GLOBAL D'APPELS V13.1 EXÉCUTÉS  : {format_iso_ca_int(workload.aggregate_validation_calls)}")
    p(f"TOTAL GLOBAL DE RÉÉCHANTILLONNAGES    : {format_iso_ca_int(workload.aggregate_bootstrap_resamples)}")
    p()

    p("5. BILAN GLOBAL DES OBSERVATIONS ET PERFORMANCES INFERENTIELLES")
    separator("-")
    n_obs_total = len(details_df)
    n_status_ok = int(details_df["status"].eq(SimulationStatus.OK.value).sum())
    n_status_insufficient = int(details_df["status"].eq(SimulationStatus.INSUFFICIENT_DATA.value).sum())
    n_status_errors = int(details_df["status"].eq(SimulationStatus.EXECUTION_ERROR.value).sum())
    n_estimand_def = int(details_df["estimand_defined"].sum())
    n_ci_available = int(details_df["ci_available"].fillna(False).astype(bool).sum())

    # Couverture inconditionnelle globale
    series_cov_uncond = details_df.loc[details_df["estimand_defined"], "coverage"]
    rate_cov_uncond = (
        float(series_cov_uncond.fillna(False).astype(bool).mean())
        if n_estimand_def > 0
        else float("nan")
    )

    # Couverture conditionnelle globale
    mask_cond = details_df["estimand_defined"] & details_df["ci_available"].fillna(False).astype(bool)
    rate_cov_cond = (
        float(details_df.loc[mask_cond, "coverage"].dropna().astype(bool).mean())
        if mask_cond.sum() > 0
        else float("nan")
    )

    series_pt_err = details_df.loc[
        details_df["estimand_defined"] & details_df["status"].eq(SimulationStatus.OK.value),
        "point_error",
    ].dropna()

    series_sq_err = details_df.loc[
        details_df["estimand_defined"] & details_df["status"].eq(SimulationStatus.OK.value),
        "squared_error",
    ].dropna()

    mean_bias_val = float(series_pt_err.mean()) if len(series_pt_err) else float("nan")
    if len(series_sq_err) > 0:
        mean_sq = float(series_sq_err.mean())
        rmse_global = math.sqrt(mean_sq) if mean_sq >= 0.0 else float("nan")
    else:
        rmse_global = float("nan")

    p(f"Cellules d'évaluation exécutées      : {format_iso_ca_int(n_obs_total)}")
    p(f"Résultats V13.1 nominaux valides      : {format_iso_ca_int(n_status_ok)} ({format_iso_ca_pct(n_status_ok / n_obs_total)})")
    p(f"Exclusions données insuffisantes (n<2): {format_iso_ca_int(n_status_insufficient)} ({format_iso_ca_pct(n_status_insufficient / n_obs_total)})")
    p(f"Erreurs / Exceptions logicielles     : {format_iso_ca_int(n_status_errors)} ({format_iso_ca_pct(n_status_errors / n_obs_total)})")
    p(f"Nombre d'estimands théoriques définis : {format_iso_ca_int(n_estimand_def)}")
    p(f"Intervalles de confiance disponibles  : {format_iso_ca_int(n_ci_available)} ({format_iso_ca_pct(n_ci_available / n_estimand_def if n_estimand_def else 0)})")
    p(f"Taux de couverture INCONDITIONNELLE   : {format_iso_ca_pct(rate_cov_uncond)}")
    p(f"Taux de couverture CONDITIONNELLE     : {format_iso_ca_pct(rate_cov_cond)}")
    p(f"Biais moyen d'estimation ponctuelle  : {format_iso_ca_float(mean_bias_val, 6)}")
    p(f"RMSE (Erreur quadratique moyenne)     : {format_iso_ca_float(rmse_global, 6)}")
    p()

    p("6. DIAGNOSTIC DE STABILITÉ CONDITIONNELLE DU BOOTSTRAP")
    separator("-")
    if stability_summary_df is None:
        p("L'audit de stabilité conditionnelle n'a pas été activé pour cette exécution (--no-stability).")
    elif stability_summary_df.empty:
        p("L'audit de stabilité conditionnelle a été exécuté mais aucune donnée n'a pu être agrégée.")
    else:
        s_point_sd = stability_summary_df["max_within_dataset_point_sd"].dropna()
        max_pt_sd = float(s_point_sd.max()) if len(s_point_sd) else float("nan")

        s_ci_width_sd = stability_summary_df["mean_ci_width_sd"].dropna()
        mean_w_sd = float(s_ci_width_sd.mean()) if len(s_ci_width_sd) else float("nan")

        p(f"Maximum de la SD intra-dataset de effect_value : {format_iso_ca_float(max_pt_sd, 8)}")
        if math.isfinite(max_pt_sd) and max_pt_sd < 1e-11:
            p("  -> CONFORME : L'estimation ponctuelle est strictement invariante au seed bootstrap.")
        else:
            p("  -> ATTENTION : Dérive détectée dans l'estimation ponctuelle lors du bootstrap.")

        p(f"Moyenne de la SD intra-dataset de la largeur IC : {format_iso_ca_float(mean_w_sd, 6)}")
        p("  -> Mesure la sensibilité stochastique des percentiles bootstrap à taille n fixée.")
    p()

    p("7. TAXONOMIE COMPLÈTE DES ERREURS ET DES EXCLUSIONS MÉTHODOLOGIQUES")
    separator("-")
    df_non_ok = details_df.loc[
        details_df["status"].isin([SimulationStatus.EXECUTION_ERROR.value, SimulationStatus.INSUFFICIENT_DATA.value]),
        ["status", "metric", "error_type", "error_message"],
    ]

    if df_non_ok.empty:
        p("Aucune exception logicielle ni aucune exclusion d'échantillonnage n'a été recensée.")
    else:
        counts = df_non_ok.value_counts().reset_index(name="occurrence_count")
        for _, row in counts.iterrows():
            p(
                f"[{row['status']}] Métrique: {row['metric']} | Type: {row['error_type']} | "
                f"Occurrences: {row['occurrence_count']} | Détail: {row['error_message']}"
            )
    p()

    separator("=")
    p("FIN DU RAPPORT SCIENTIFIQUE D'AUDIT")
    separator("=")
    p()

    return "\n".join(lines)


# ==============================================================================
# PIPELINE CENTRALISÉ D'ÉCRITURE SUR DISQUE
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
    """Enregistre de manière ordonnée et atomique tous les artéfacts d'audit."""
    output_directory.mkdir(parents=True, exist_ok=True)

    if write_detailed_csv:
        details_path = output_directory / f"{file_prefix}_details.csv"
        details_df.to_csv(details_path, index=False, encoding=FILE_ENCODING, float_format=CSV_FLOAT_FORMAT)

    summary_path = output_directory / f"{file_prefix}_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding=FILE_ENCODING, float_format=CSV_FLOAT_FORMAT)

    if stability_details_df is not None:
        stab_det_path = output_directory / f"{file_prefix}_stability_details.csv"
        stability_details_df.to_csv(stab_det_path, index=False, encoding=FILE_ENCODING, float_format=CSV_FLOAT_FORMAT)

    if stability_dataset_summary_df is not None:
        stab_ds_path = output_directory / f"{file_prefix}_stability_dataset_summary.csv"
        stability_dataset_summary_df.to_csv(
            stab_ds_path, index=False, encoding=FILE_ENCODING, float_format=CSV_FLOAT_FORMAT
        )

    if stability_summary_df is not None:
        stab_sum_path = output_directory / f"{file_prefix}_stability_summary.csv"
        stability_summary_df.to_csv(stab_sum_path, index=False, encoding=FILE_ENCODING, float_format=CSV_FLOAT_FORMAT)

    report_path = output_directory / f"{file_prefix}_report.txt"
    report_path.write_text(report_text, encoding=FILE_ENCODING)


# ==============================================================================
# ORCHESTRATEUR PRINCIPAL DE CAMPAGNE MONTE CARLO
# ==============================================================================

def execute_monte_carlo_campaign(args: argparse.Namespace) -> pd.DataFrame:
    """Exécute l'ensemble de la campagne Monte Carlo sur les 288 scénarios."""
    collected_rows: List[SimulationResultRow] = []
    total_scenarios = get_total_scenario_count()
    total_sim_units = total_scenarios * args.n_simulations
    completed_sims = 0
    t0 = time.time()

    for scenario in enumerate_experimental_scenarios():
        sys.stdout.write(
            f"\n[SCÉNARIO {scenario.scenario_index + 1:03d} / {total_scenarios:03d}] "
            f"Famille={scenario.family:<12} | n={scenario.n:02d} | "
            f"target_dz={scenario.target_dz:.2f} | missingness={format_iso_ca_pct(scenario.missingness, 0)}\n"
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
# CLI, VALIDATION DES PARAMÈTRES ET MAIN RUNNER
# ==============================================================================

def parse_command_line_arguments() -> argparse.ArgumentParser:
    """Construit l'analyseur d'arguments CLI de l'audit."""
    parser = argparse.ArgumentParser(
        description="Audit Monte Carlo Industriel de la Validation Statistique V13.1."
    )
    parser.add_argument(
        "--n-simulations",
        type=int,
        default=DEFAULT_N_SIMULATIONS,
        help=f"Nombre de simulations indépendantes par scénario (défaut : {DEFAULT_N_SIMULATIONS}).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_N_BOOTSTRAP,
        help=f"Nombre de réplications bootstrap par appel V13.1 (défaut : {DEFAULT_N_BOOTSTRAP}, min {MIN_AUDIT_BOOTSTRAP}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Graine pseudo-aléatoire maîtresse (défaut : {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="audit_monte_carlo_v13_1",
        help="Préfixe nominatif des artéfacts en sortie.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Répertoire cible d'enregistrement des résultats.",
    )
    parser.add_argument(
        "--no-stability",
        action="store_true",
        help="Désactive l'audit de stabilité conditionnelle.",
    )
    parser.add_argument(
        "--stability-datasets",
        type=int,
        default=DEFAULT_N_STABILITY_DATASETS,
        help=f"Nombre de jeux de données fixes par scénario pour la stabilité (défaut : {DEFAULT_N_STABILITY_DATASETS}).",
    )
    parser.add_argument(
        "--stability-bootstrap-seeds",
        type=int,
        default=DEFAULT_N_STABILITY_BOOTSTRAP_SEEDS,
        help=f"Nombre de graines bootstrap par jeu fixé pour la stabilité (défaut : {DEFAULT_N_STABILITY_BOOTSTRAP_SEEDS}).",
    )
    parser.add_argument(
        "--force-large",
        action="store_true",
        help="Dépasse la limite de sécurité sur la charge combinatoire totale de rééchantillonnage.",
    )
    parser.add_argument(
        "--no-details",
        action="store_true",
        help="Désactive l'écriture du CSV détaillé de la campagne Monte Carlo (économie d'espace disque).",
    )
    return parser


def validate_input_parameters(args: argparse.Namespace) -> None:
    """Valide la cohérence des arguments de la ligne de commande."""
    if args.n_simulations < 1:
        raise ValueError(f"Le paramètre --n-simulations doit être >= 1. Reçu : {args.n_simulations}")
    if args.n_bootstrap < MIN_AUDIT_BOOTSTRAP:
        raise ValueError(
            f"Le paramètre --n-bootstrap doit être >= {MIN_AUDIT_BOOTSTRAP} (exigence du moteur V13.1). "
            f"Reçu : {args.n_bootstrap}"
        )
    if args.stability_datasets < 1:
        raise ValueError(f"Le paramètre --stability-datasets doit être >= 1. Reçu : {args.stability_datasets}")
    if args.stability_bootstrap_seeds < 1:
        raise ValueError(
            f"Le paramètre --stability-bootstrap-seeds doit être >= 1. Reçu : {args.stability_bootstrap_seeds}"
        )


def main() -> int:
    """Point d'entrée exécutable principal de l'audit."""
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

        if workload.aggregate_bootstrap_resamples > MAX_ESTIMATED_BOOTSTRAP_RESAMPLES and not args.force_large:
            sys.stderr.write(
                "\n[SÉCURITÉ] Exécution bloquée par le garde-fou de volumétrie stochastique.\n"
                f"Cette configuration requiert {format_iso_ca_int(workload.aggregate_bootstrap_resamples)} "
                "rééchantillonnages bootstrap, ce qui dépasse le plafond de sécurité "
                f"({format_iso_ca_int(MAX_ESTIMATED_BOOTSTRAP_RESAMPLES)}).\n"
                "Ajoutez le drapeau --force-large à votre commande pour exécuter explicitement cette charge.\n\n"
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

        report_text = generate_comprehensive_audit_report(
            details_df=details_df,
            summary_df=summary_df,
            stability_summary_df=stability_summary_df,
            workload=workload,
            args=args,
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
        sys.stdout.write("AUDIT SCIENTIFIQUE ACHEVÉ AVEC SUCCÈS\n")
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
        return 0

    except KeyboardInterrupt:
        sys.stderr.write("\n[INTERRUPTION] Audit interrompu par l'utilisateur.\n")
        return 130
