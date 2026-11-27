from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


GROUPS = (
    "plasticity_control",
    "plasticity_perturbed",
)


def _is_missing_label(series: pd.Series) -> pd.Series:
    """
    Identifie les identifiants ou labels absents.

    Sont considérés comme absents :
    - NaN ou None ;
    - chaînes vides ;
    - chaînes contenant uniquement des espaces.
    """
    return (
        series.isna()
        | series.astype("string").str.strip().eq("")
    )


def delta_post(
    df: pd.DataFrame,
    value_col: str = "outcome",
) -> pd.DataFrame:
    """
    Calcule la différence moyenne entre les contenus A et B.

    Retourne une ligne par participant et par condition.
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

    data = df.loc[
        ~_is_missing_label(df["participant"])
        & ~_is_missing_label(df["plasticity"])
        & ~df["contenu"].isna()
        & ~df[value_col].isna()
    ].copy()

    means = (
        data.groupby(
            [
                "participant",
                "plasticity",
                "contenu",
            ],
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

    output = pd.DataFrame(
        {
            "delta": means["A"] - means["B"],
        }
    )

    return output.reset_index()


def compare_plasticity(
    delta: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Compare les deltas A-B entre les deux conditions
    dans un plan intra-sujet.

    La valeur p est renvoyée à titre descriptif.
    La validation selon un seuil d'effet est réalisée
    par validate_manipulation.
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

    data = delta.loc[
        ~_is_missing_label(delta["participant"])
        & ~_is_missing_label(delta["plasticity"])
        & ~delta["delta"].isna()
    ].copy()

    observed_groups = set(data["plasticity"])

    unknown_groups = (
        observed_groups - set(GROUPS)
    )

    if unknown_groups:
        raise ValueError(
            "Conditions non reconnues : "
            f"{list(unknown_groups)}"
        )

    missing_groups = (
        set(GROUPS) - observed_groups
    )

    if missing_groups:
        raise ValueError(
            "Groupe(s) manquant(s) : "
            f"{list(missing_groups)}"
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

    difference = control - perturbed

    t_stat, p_value = stats.ttest_rel(
        control,
        perturbed,
    )

    difference_sd = difference.std(ddof=1)

    cohen_dz = (
        difference.mean() / difference_sd
        if difference_sd > 0
        else np.nan
    )

    return {
        "n": int(len(wide)),
        "delta_control": float(
            control.mean()
        ),
        "delta_perturbed": float(
            perturbed.mean()
        ),
        "t": float(t_stat),
        "p": float(p_value),
        "cohen_dz": float(cohen_dz),
    }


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
        "omit_trials":
            ignore les mesures NaN au niveau des essais.

        "exclude_participant":
            exclut tout participant possédant au moins
            une mesure NaN.

    min_valid_per_condition:
        nombre minimal de mesures valides requis par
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

    if min_valid_per_condition < 1:
        raise ValueError(
            "min_valid_per_condition doit être >= 1."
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

    missing_measurement_mask = data[
        plasticity_col
    ].isna()

    valid_condition_mask = (
        ~missing_condition_mask
    )

    observed_groups = set(
        data.loc[
            valid_condition_mask,
            group_col,
        ].dropna()
    )

    unknown_groups = (
        observed_groups - set(GROUPS)
    )

    if unknown_groups:
        raise ValueError(
            "Conditions non reconnues : "
            f"{list(unknown_groups)}. "
            f"Conditions attendues : {list(GROUPS)}."
        )

    missing_expected_groups = (
        set(GROUPS) - observed_groups
    )

    if missing_expected_groups:
        raise ValueError(
            "Groupe(s) manquant(s) : "
            f"{list(missing_expected_groups)}"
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
        ]
        .dropna()
        .unique()
    )

    all_participants = pd.Index(
        data.loc[
            valid_id_condition_mask,
            participant_col,
        ]
        .drop_duplicates()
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
            [
                participant_col,
                group_col,
            ],
            observed=True,
        )[plasticity_col]
        .mean()
        .unstack(group_col)
    )

    counts = (
        work.groupby(
            [
                participant_col,
                group_col,
            ],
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

    excluded_participants = counts.index[
        ~complete_mask
    ].tolist()

    paired = (
        means.reindex(
            index=counts.index[complete_mask],
            columns=GROUPS,
        )
        .dropna()
    )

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
        "participants_with_nan": list(
            participants_with_nan
        ),
        "n_excluded_for_nan_policy": int(
            len(excluded_for_nan)
        ),
        "n_excluded_missing": int(
            len(excluded_participants)
        ),
        "excluded_participants": (
            excluded_participants
        ),
        "n_complete_participants": int(
            len(paired)
        ),
        "nan_policy": nan_policy,
        "min_valid_per_condition": int(
            min_valid_per_condition
        ),
    }

    return paired, report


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
) -> Dict[str, Any]:
    """
    Valide une manipulation dans un plan intra-sujet.

    La décision repose sur un seuil d'effet préenregistré,
    et non sur p < 0,05.
    """

    if min_effect is None:
        raise ValueError(
            "Un seuil d'effet préenregistré doit être fourni."
        )

    if not np.isfinite(min_effect) or min_effect <= 0:
        raise ValueError(
            "Le seuil d'effet doit être fini et strictement positif."
        )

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
        min_valid_per_condition=(
            min_valid_per_condition
        ),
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

    mean_difference = float(
        differences.mean()
    )

    difference_sd = float(
        differences.std(ddof=1)
    )

    if difference_sd > 0:
        cohen_dz = (
            mean_difference / difference_sd
        )
    else:
        cohen_dz = np.nan

    if effect_metric == "cohen_dz":
        effect_value = cohen_dz
    else:
        effect_value = mean_difference

    if np.isnan(effect_value):
        raise ValueError(
            "L'effet choisi ne peut pas être calculé : "
            "écart-type nul ou données insuffisantes."
        )

    if expected_direction == (
        "control_gt_perturbed"
    ):
        signed_effect = effect_value

    elif expected_direction == (
        "perturbed_gt_control"
    ):
        signed_effect = -effect_value

    else:
        signed_effect = abs(effect_value)

    t_stat, p_value = stats.ttest_rel(
        control,
        perturbed,
    )

    n = len(differences)
    standard_error = stats.sem(differences)

    t_critical = stats.t.ppf(
        0.975,
        df=n - 1,
    )

    ci_low = (
        mean_difference
        - t_critical * standard_error
    )

    ci_high = (
        mean_difference
        + t_critical * standard_error
    )

    return {
        **missing_report,
        "n": int(n),
        "moyenne_control": float(
            control.mean()
        ),
        "moyenne_perturbed": float(
            perturbed.mean()
        ),
        "difference_moyenne_control_minus_perturbed": (
            mean_difference
        ),
        "cohen_dz": float(cohen_dz),
        "effect_metric": effect_metric,
        "effect_value": float(effect_value),
        "effect_threshold": float(min_effect),
        "expected_direction": (
            expected_direction
        ),
        "t": float(t_stat),
        "p_descriptif": float(p_value),
        "ci95_difference_low": float(ci_low),
        "ci95_difference_high": float(ci_high),
        "valide": bool(
            signed_effect >= min_effect
        ),
    }
