
# plasticity_v13_1.py
# Version V13.1 — Validation statistique de la manipulation de plasticité

from typing import Any, Dict, Optional, Tuple

import math

import numpy as np
import pandas as pd
from scipy import stats


__version__ = "13.1"


GROUPS = (
    "plasticity_control",
    "plasticity_perturbed",
)

MIN_VALID_BOOTSTRAP = 100
MIN_BOOTSTRAP_VALID_RATE = 0.80


# ============================================================
# VALIDATION DES PARAMÈTRES
# ============================================================

def _validate_ci_level(ci_level: float) -> float:
    if (
        isinstance(ci_level, (bool, np.bool_))
        or not isinstance(
            ci_level,
            (int, float, np.integer, np.floating),
        )
        or not np.isfinite(ci_level)
        or not 0 < ci_level < 1
    ):
        raise ValueError(
            "ci_level doit être numérique, fini "
            "et strictement compris entre 0 et 1."
        )

    return float(ci_level)


def _validate_seed(seed: int) -> int:
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
    ):
        raise ValueError(
            "seed doit être un entier."
        )

    if seed < 0:
        raise ValueError(
            "seed doit être positif ou nul."
        )

    return int(seed)


def _validate_n_bootstrap(n_bootstrap: int) -> int:
    if (
        isinstance(n_bootstrap, (bool, np.bool_))
        or not isinstance(n_bootstrap, (int, np.integer))
        or n_bootstrap < 1000
    ):
        raise ValueError(
            "n_bootstrap doit être un entier >= 1000."
        )

    return int(n_bootstrap)


def _validate_min_effect(min_effect: Optional[float]) -> float:
    if min_effect is None:
        raise ValueError(
            "Un seuil d'effet préenregistré doit être fourni."
        )

    if (
        isinstance(min_effect, (bool, np.bool_))
        or not isinstance(
            min_effect,
            (int, float, np.integer, np.floating),
        )
        or not np.isfinite(min_effect)
        or min_effect <= 0
    ):
        raise ValueError(
            "min_effect doit être numérique, fini "
            "et strictement positif."
        )

    return float(min_effect)


def _validate_min_valid_per_condition(value: int) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 1
    ):
        raise ValueError(
            "min_valid_per_condition doit être "
            "un entier >= 1."
        )

    return int(value)


# ============================================================
# OUTILS INTERNES
# ============================================================

def _is_missing_label(series: pd.Series) -> pd.Series:
    """Identifie NaN, None, chaînes vides ou espaces."""
    return (
        series.isna()
        | series.astype("string").str.strip().eq("")
    )


def _safe_paired_ttest(
    differences: np.ndarray,
) -> Tuple[float, float]:
    """
    Effectue un test t apparié à partir des différences
    intra-sujet : control - perturbed.

    Le calcul est équivalent à un test t à un échantillon
    contre zéro.

    Cas particuliers :
        - différences toutes nulles : t=0, p=1 ;
        - différences constantes non nulles : t infini,
          p=0 ;
        - variance non nulle : calcul du test t classique.

    Retourne :
        (statistique t, valeur p bilatérale).

    Ce test reste descriptif. Il ne remplace pas le critère
    de validation fondé sur l'intervalle de confiance.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    if differences.ndim != 1:
        raise ValueError(
            "differences doit être un tableau unidimensionnel."
        )

    if len(differences) < 2:
        raise ValueError(
            "Au moins deux différences sont nécessaires "
            "pour le test t apparié."
        )

    if not np.isfinite(differences).all():
        raise ValueError(
            "Les différences doivent être finies."
        )

    mean_difference = float(
        np.mean(differences)
    )

    difference_sd = float(
        np.std(differences, ddof=1)
    )

    if difference_sd == 0.0:
        if mean_difference == 0.0:
            return 0.0, 1.0

        return (
            math.copysign(float("inf"), mean_difference),
            0.0,
        )

    t_stat = (
        mean_difference
        / (difference_sd / math.sqrt(len(differences)))
    )

    p_value = float(
        2.0 * stats.t.sf(
            abs(t_stat),
            df=len(differences) - 1,
        )
    )

    return float(t_stat), p_value


def _stable_sorted(values) -> list:
    """Tri déterministe des identifiants, y compris de types mixtes."""
    return sorted(
        (_to_python_scalar(value) for value in values),
        key=lambda value: str(value),
    )


def _to_python_scalar(value):
    """Convertit les scalaires NumPy en types Python."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _numeric_series(
    series: pd.Series,
    column_name: str,
) -> pd.Series:
    """Convertit une série en numérique et refuse les infinis."""
    numeric = pd.to_numeric(series, errors="raise")

    values = numeric.to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    if np.isinf(values).any():
        raise ValueError(
            f"La colonne '{column_name}' contient "
            "des valeurs infinies."
        )

    return numeric


# ============================================================
# DELTA A - B
# ============================================================

def delta_post(
    df: pd.DataFrame,
    value_col: str = "outcome",
) -> pd.DataFrame:
    """
    Calcule la différence moyenne A - B.

    Retourne une ligne par participant et condition.
    """

    required = {
        "participant",
        "plasticity",
        "contenu",
        value_col,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Colonnes manquantes : {sorted(missing)}"
        )

    data = df.copy()

    data[value_col] = _numeric_series(
        data[value_col],
        value_col,
    )

    valid_mask = (
        ~_is_missing_label(data["participant"])
        & ~_is_missing_label(data["plasticity"])
        & ~data["contenu"].isna()
        & data[value_col].notna()
    )

    data = data.loc[valid_mask].copy()

    if data.empty:
        raise ValueError(
            "Aucune observation valide après filtrage."
        )

    means = (
        data.groupby(
            ["participant", "plasticity", "contenu"],
            observed=True,
        )[value_col]
        .mean()
        .unstack("contenu")
    )

    for content in ("A", "B"):
        if content not in means.columns:
            raise ValueError(
                f"Contenu manquant : {content}"
            )

    output = pd.DataFrame({
        "delta": means["A"] - means["B"],
    })

    return output.reset_index()


# ============================================================
# COMPARAISON DES CONDITIONS
# ============================================================

def compare_plasticity(
    delta: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Compare les deltas A-B entre les deux conditions
    dans un plan intra-sujet.

    La valeur p est descriptive.
    """

    required = {
        "participant",
        "plasticity",
        "delta",
    }

    missing = required - set(delta.columns)

    if missing:
        raise ValueError(
            f"Colonnes manquantes : {sorted(missing)}"
        )

    data = delta.copy()

    data["delta"] = _numeric_series(
        data["delta"],
        "delta",
    )

    data = data.loc[
        ~_is_missing_label(data["participant"])
        & ~_is_missing_label(data["plasticity"])
        & data["delta"].notna()
    ].copy()

    observed_groups = set(data["plasticity"])

    unknown_groups = observed_groups - set(GROUPS)

    if unknown_groups:
        raise ValueError(
            "Conditions non reconnues : "
            f"{_stable_sorted(unknown_groups)}"
        )

    missing_groups = set(GROUPS) - observed_groups

    if missing_groups:
        raise ValueError(
            "Groupe(s) manquant(s) : "
            f"{_stable_sorted(missing_groups)}"
        )

    if data.duplicated(
        ["participant", "plasticity"]
    ).any():
        raise ValueError(
            "Plusieurs deltas existent pour un même "
            "participant et une même condition."
        )

    wide = (
        data.pivot(
            index="participant",
            columns="plasticity",
            values="delta",
        )
        .dropna(subset=list(GROUPS))
    )

    if len(wide) < 2:
        raise ValueError(
            "Au moins deux participants complets "
            "sont nécessaires."
        )

    control = wide[
        "plasticity_control"
    ].to_numpy(dtype=float)

    perturbed = wide[
        "plasticity_perturbed"
    ].to_numpy(dtype=float)

    differences = control - perturbed

    if not np.isfinite(differences).all():
        raise ValueError(
            "Les différences entre conditions "
            "doivent être finies."
        )

    t_stat, p_value = _safe_paired_ttest(
        differences
    )

    difference_sd = differences.std(ddof=1)

    cohen_dz = (
        differences.mean() / difference_sd
        if difference_sd > 0
        else np.nan
    )

    return {
        "n": int(len(wide)),
        "delta_control": float(control.mean()),
        "delta_perturbed": float(perturbed.mean()),
        "difference_moyenne": float(differences.mean()),
        "t": float(t_stat),
        "p": float(p_value),
        "cohen_dz": float(cohen_dz),
    }


# ============================================================
# PRÉPARATION DES DONNÉES APPARIÉES
# ============================================================

def prepare_paired_data(
    df: pd.DataFrame,
    plasticity_col: str = "plasticity_index",
    group_col: str = "plasticity",
    participant_col: str = "participant",
    nan_policy: str = "omit_trials",
    min_valid_per_condition: int = 1,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Prépare les données pour une comparaison intra-sujet.

    nan_policy:
        omit_trials:
            Ignore les mesures NaN au niveau des essais.

        exclude_participant:
            Exclut tout participant possédant au moins
            une mesure NaN.

    min_valid_per_condition:
        Nombre minimal de mesures valides requis par
        participant et par condition.
    """

    if nan_policy not in {
        "omit_trials",
        "exclude_participant",
    }:
        raise ValueError(
            "nan_policy doit être "
            "'omit_trials' ou 'exclude_participant'."
        )

    min_valid_per_condition = (
        _validate_min_valid_per_condition(
            min_valid_per_condition
        )
    )

    required = {
        participant_col,
        group_col,
        plasticity_col,
    }

    missing_columns = required - set(df.columns)

    if missing_columns:
        raise ValueError(
            "Colonnes manquantes : "
            f"{sorted(missing_columns)}"
        )

    data = df.copy()

    missing_participant_mask = _is_missing_label(
        data[participant_col]
    )

    missing_condition_mask = _is_missing_label(
        data[group_col]
    )

    measurement = _numeric_series(
        data[plasticity_col],
        plasticity_col,
    )

    missing_measurement_mask = measurement.isna()

    data[plasticity_col] = measurement

    valid_condition_mask = ~missing_condition_mask

    observed_groups = set(
        data.loc[
            valid_condition_mask,
            group_col,
        ].dropna()
    )

    unknown_groups = observed_groups - set(GROUPS)

    if unknown_groups:
        raise ValueError(
            "Conditions non reconnues : "
            f"{_stable_sorted(unknown_groups)}. "
            f"Conditions attendues : {list(GROUPS)}."
        )

    missing_expected_groups = set(GROUPS) - observed_groups

    if missing_expected_groups:
        raise ValueError(
            "Groupe(s) manquant(s) : "
            f"{_stable_sorted(missing_expected_groups)}"
        )

    valid_id_condition_mask = (
        ~missing_participant_mask
        & ~missing_condition_mask
    )

    participants_with_nan = set(
        data.loc[
            valid_id_condition_mask
            & missing_measurement_mask,
            participant_col,
        ].dropna().unique()
    )

    all_participants = pd.Index(
        data.loc[
            valid_id_condition_mask,
            participant_col,
        ].drop_duplicates()
    )

    if nan_policy == "exclude_participant":
        excluded_for_nan = participants_with_nan

        work = data.loc[
            valid_id_condition_mask
            & ~data[participant_col].isin(
                excluded_for_nan
            )
            & ~missing_measurement_mask
        ].copy()

    else:
        excluded_for_nan = set()

        work = data.loc[
            valid_id_condition_mask
            & ~missing_measurement_mask
        ].copy()

    means = (
        work.groupby(
            [participant_col, group_col],
            observed=True,
        )[plasticity_col]
        .mean()
        .unstack(group_col)
    )

    counts = (
        work.groupby(
            [participant_col, group_col],
            observed=True,
        )[plasticity_col]
        .count()
        .unstack(group_col)
        .reindex(
            index=all_participants,
            columns=GROUPS,
            fill_value=0,
        )
        .fillna(0)
    )

    complete_mask = (
        counts >= min_valid_per_condition
    ).all(axis=1)

    excluded_participants = _stable_sorted(
        counts.index[~complete_mask].tolist()
    )

    paired = means.reindex(
        index=counts.index[complete_mask],
        columns=GROUPS,
    ).dropna()

    report = {
        "n_rows_input": int(len(data)),
        "n_rows_missing_participant_id": int(
            missing_participant_mask.sum()
        ),
        "n_rows_missing_condition": int(
            missing_condition_mask.sum()
        ),
        "n_nan_measurements": int(
            missing_measurement_mask.sum()
        ),
        "n_participants_total": int(
            len(all_participants)
        ),
        "n_participants_with_nan": int(
            len(participants_with_nan)
        ),
        "participants_with_nan": _stable_sorted(
            participants_with_nan
        ),
        "n_excluded_for_nan_policy": int(
            len(excluded_for_nan)
        ),
        "n_excluded_missing": int(
            len(excluded_participants)
        ),
        "excluded_participants": excluded_participants,
        "n_complete_participants": int(len(paired)),
        "nan_policy": nan_policy,
        "min_valid_per_condition": int(
            min_valid_per_condition
        ),
    }

    return paired, report


# ============================================================
# BOOTSTRAP DE L'EFFET
# ============================================================

def _bootstrap_effect_ci(
    differences: np.ndarray,
    effect_metric: str,
    ci_level: float = 0.95,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Calcule un IC bootstrap apparié par percentile.

    L'unité de rééchantillonnage est le participant,
    à travers sa différence intra-sujet.

    Le seuil minimal de réplications valides est :

        max(
            MIN_VALID_BOOTSTRAP,
            ceil(MIN_BOOTSTRAP_VALID_RATE * n_bootstrap)
        )

    Si ce seuil n'est pas atteint, la fonction ne lève
    pas d'exception. Elle retourne explicitement :

        ci_available = False
        ci_low = NaN
        ci_high = NaN
        ci_unavailable_reason = explication

    Pour Cohen dz, les réplications dont l'écart-type
    est nul sont indéfinies et sont exclues.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    if differences.ndim != 1:
        raise ValueError(
            "differences doit être un tableau unidimensionnel."
        )

    if not np.isfinite(differences).all():
        raise ValueError(
            "Les différences doivent être finies."
        )

    ci_level = _validate_ci_level(ci_level)
    n_bootstrap = _validate_n_bootstrap(n_bootstrap)
    seed = _validate_seed(seed)

    if len(differences) < 2:
        raise ValueError(
            "Au moins deux différences sont nécessaires."
        )

    if effect_metric not in {
        "cohen_dz",
        "raw_mean_difference",
    }:
        raise ValueError(
            "effect_metric non reconnu."
        )

    rng = np.random.default_rng(seed)
    n = len(differences)

    bootstrap_effects = np.empty(
        n_bootstrap,
        dtype=float,
    )

    for index in range(n_bootstrap):
        sample = rng.choice(
            differences,
            size=n,
            replace=True,
        )

        if effect_metric == "raw_mean_difference":
            effect = sample.mean()

        else:
            sample_sd = sample.std(ddof=1)

            effect = (
                sample.mean() / sample_sd
                if sample_sd > 0
                else np.nan
            )

        bootstrap_effects[index] = effect

    valid_effects = bootstrap_effects[
        np.isfinite(bootstrap_effects)
    ]

    n_valid = int(len(valid_effects))

    bootstrap_valid_rate = float(
        n_valid / n_bootstrap
    )

    minimum_required = max(
        MIN_VALID_BOOTSTRAP,
        math.ceil(
            MIN_BOOTSTRAP_VALID_RATE * n_bootstrap
        ),
    )

    if n_valid < minimum_required:
        return {
            "ci_available": False,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "ci_unavailable_reason": (
                "Nombre insuffisant de réplications bootstrap "
                f"valides : {n_valid}/{n_bootstrap}. "
                f"Minimum requis : {minimum_required} "
                f"({MIN_BOOTSTRAP_VALID_RATE:.0%})."
            ),
            "n_bootstrap_requested": int(n_bootstrap),
            "n_bootstrap_valid": n_valid,
            "bootstrap_valid_rate": bootstrap_valid_rate,
            "minimum_required": int(minimum_required),
        }

    alpha = 1.0 - ci_level

    ci_low, ci_high = np.quantile(
        valid_effects,
        [alpha / 2, 1.0 - alpha / 2],
    )

    return {
        "ci_available": True,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_unavailable_reason": None,
        "n_bootstrap_requested": int(n_bootstrap),
        "n_bootstrap_valid": n_valid,
        "bootstrap_valid_rate": bootstrap_valid_rate,
        "minimum_required": int(minimum_required),
    }


# ============================================================
# VALIDATION DE LA MANIPULATION
# ============================================================

def validate_manipulation(
    df: pd.DataFrame,
    plasticity_col: str = "plasticity_index",
    group_col: str = "plasticity",
    participant_col: str = "participant",
    min_effect: Optional[float] = None,
    effect_metric: str = "cohen_dz",
    expected_direction: str = "control_gt_perturbed",
    nan_policy: str = "omit_trials",
    min_valid_per_condition: int = 1,
    ci_level: float = 0.95,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Valide une manipulation intra-sujet par IC bootstrap
    et seuil minimal d'effet préétabli.

    control_gt_perturbed:
        borne basse de l'IC >= min_effect.

    perturbed_gt_control:
        borne haute de l'IC <= -min_effect.

    two_sided:
        l'IC est entièrement au-delà de la zone pratique
        [-min_effect, +min_effect].

    Si l'IC bootstrap est indisponible :
        - ci_available = False ;
        - les bornes de l'IC sont NaN ;
        - valide = False.
    """

    min_effect = _validate_min_effect(min_effect)
    ci_level = _validate_ci_level(ci_level)
    n_bootstrap = _validate_n_bootstrap(n_bootstrap)
    seed = _validate_seed(seed)

    valid_metrics = {
        "cohen_dz",
        "raw_mean_difference",
    }

    if effect_metric not in valid_metrics:
        raise ValueError(
            "effect_metric doit être "
            "'cohen_dz' ou 'raw_mean_difference'."
        )

    valid_directions = {
        "control_gt_perturbed",
        "perturbed_gt_control",
        "two_sided",
    }

    if expected_direction not in valid_directions:
        raise ValueError(
            "expected_direction non reconnu."
        )

    paired, missing_report = prepare_paired_data(
        df=df,
        plasticity_col=plasticity_col,
        group_col=group_col,
        participant_col=participant_col,
        nan_policy=nan_policy,
        min_valid_per_condition=min_valid_per_condition,
    )

    if len(paired) < 2:
        raise ValueError(
            "Au moins deux participants complets "
            "sont nécessaires ; "
            f"{len(paired)} disponible(s), "
            f"{missing_report['n_excluded_missing']} "
            "exclu(s) pour données manquantes."
        )

    control = paired[
        "plasticity_control"
    ].to_numpy(dtype=float)

    perturbed = paired[
        "plasticity_perturbed"
    ].to_numpy(dtype=float)

    differences = control - perturbed

    if not np.isfinite(differences).all():
        raise ValueError(
            "Les différences entre conditions "
            "doivent être finies."
        )

    mean_difference = float(
        differences.mean()
    )

    difference_sd = float(
        differences.std(ddof=1)
    )

    cohen_dz = (
        mean_difference / difference_sd
        if difference_sd > 0
        else np.nan
    )

    effect_value = (
        cohen_dz
        if effect_metric == "cohen_dz"
        else mean_difference
    )

    if not np.isfinite(effect_value):
        raise ValueError(
            "L'effet choisi ne peut pas être calculé."
        )

    bootstrap_report = _bootstrap_effect_ci(
        differences=differences,
        effect_metric=effect_metric,
        ci_level=ci_level,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    ci_available = bool(
        bootstrap_report["ci_available"]
    )

    ci_low = float(
        bootstrap_report["ci_low"]
    )

    ci_high = float(
        bootstrap_report["ci_high"]
    )

    if not ci_available:
        valid = False

    elif expected_direction == "control_gt_perturbed":
        valid = ci_low >= min_effect

    elif expected_direction == "perturbed_gt_control":
        valid = ci_high <= -min_effect

    else:
        valid = (
            ci_low >= min_effect
            or ci_high <= -min_effect
        )

    t_stat, p_value = _safe_paired_ttest(
        differences
    )

    return {
        **missing_report,
        "n": int(len(differences)),
        "moyenne_control": float(control.mean()),
        "moyenne_perturbed": float(perturbed.mean()),
        "difference_moyenne_control_minus_perturbed": (
            mean_difference
        ),
        "cohen_dz": float(cohen_dz),
        "effect_metric": effect_metric,
        "effect_value": float(effect_value),
        "effect_threshold": float(min_effect),
        "ci_level": float(ci_level),
        "ci_available": ci_available,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_unavailable_reason": (
            bootstrap_report["ci_unavailable_reason"]
        ),
        "effect_ci_low": ci_low,
        "effect_ci_high": ci_high,
        "ci_method": "paired_bootstrap_percentile",
        "n_bootstrap_requested": int(
            bootstrap_report["n_bootstrap_requested"]
        ),
        "n_bootstrap_valid": int(
            bootstrap_report["n_bootstrap_valid"]
        ),
        "bootstrap_valid_rate": float(
            bootstrap_report["bootstrap_valid_rate"]
        ),
        "bootstrap_minimum_required": int(
            bootstrap_report["minimum_required"]
        ),
        "expected_direction": expected_direction,
        "t": float(t_stat),
        "p_descriptif": float(p_value),
        "valide": bool(valid),
    }
