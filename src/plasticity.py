import numpy as np
import pandas as pd
from scipy import stats

GROUPS = (
    "plasticity_control",
    "plasticity_perturbed",
)


def delta_post(
    df: pd.DataFrame,
    value_col: str = "outcome",
) -> pd.DataFrame:
    required = {"participant", "plasticity", "contenu", value_col}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    means = (
        df.groupby(["participant", "plasticity", "contenu"])[value_col]
        .mean()
        .unstack("contenu")
    )

    for content in ("A", "B"):
        if content not in means.columns:
            raise ValueError(f"Contenu manquant : {content}")

    output = pd.DataFrame({"delta": means["A"] - means["B"]})
    return output.reset_index()


def compare_plasticity(delta: pd.DataFrame) -> dict:
    required = {"participant", "plasticity", "delta"}
    missing = required - set(delta.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    wide = delta.pivot(
        index="participant",
        columns="plasticity",
        values="delta",
    ).dropna()

    for group in GROUPS:
        if group not in wide.columns:
            raise ValueError(f"Groupe manquant : {group}")

    control = wide["plasticity_control"].to_numpy()
    perturbed = wide["plasticity_perturbed"].to_numpy()
    difference = control - perturbed

    t_stat, p_value = stats.ttest_rel(control, perturbed)

    difference_sd = difference.std(ddof=1)
    cohen_dz = (
        difference.mean() / difference_sd if difference_sd > 0 else np.nan
    )

    return {
        "n": int(len(wide)),
        "delta_control": float(control.mean()),
        "delta_perturbed": float(perturbed.mean()),
        "t": float(t_stat),
        "p": float(p_value),
        "cohen_dz": float(cohen_dz),
    }


def validate_manipulation(
    df: pd.DataFrame,
    plasticity_col: str = "plasticity_index",
    group_col: str = "plasticity",
    participant_col: str = "participant",
    min_effect: float | None = None,
    effect_metric: str = "cohen_dz",
    expected_direction: str = "control_gt_perturbed",
) -> dict:
    if min_effect is None:
        raise ValueError("Un seuil d'effet préenregistré doit être fourni.")

    if min_effect <= 0:
        raise ValueError("Le seuil d'effet doit être strictement positif.")

    if effect_metric not in {"cohen_dz", "raw_mean_difference"}:
        raise ValueError(
            "effect_metric doit être 'cohen_dz' ou 'raw_mean_difference'."
        )

    if expected_direction not in {
        "control_gt_perturbed",
        "perturbed_gt_control",
        "two_sided",
    }:
        raise ValueError("expected_direction non reconnu.")

    required = {participant_col, plasticity_col, group_col}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    subject_means = (
        df.groupby([participant_col, group_col])[plasticity_col]
        .mean()
        .unstack(group_col)
    )

    for group in GROUPS:
        if group not in subject_means.columns:
            raise ValueError(f"Groupe manquant : {group}")

    group_values = subject_means[list(GROUPS)]
    incomplete_mask = group_values.isna().any(axis=1)
    excluded_participants = group_values.index[incomplete_mask].tolist()
    n_excluded_missing = len(excluded_participants)
    paired = group_values.loc[~incomplete_mask]

    if len(paired) < 2:
        raise ValueError(
            "Au moins deux participants complets sont nécessaires ; "
            f"{len(paired)} disponible(s), "
            f"{n_excluded_missing} exclu(s) pour données manquantes."
        )

    control = paired["plasticity_control"].to_numpy()
    perturbed = paired["plasticity_perturbed"].to_numpy()
    differences = control - perturbed

    mean_difference = float(differences.mean())
    difference_sd = float(differences.std(ddof=1))
    cohen_dz = mean_difference / difference_sd if difference_sd > 0 else np.nan

    effect_value = cohen_dz if effect_metric == "cohen_dz" else mean_difference

    if np.isnan(effect_value):
        raise ValueError("L'effet choisi ne peut pas être calculé.")

    if expected_direction == "control_gt_perturbed":
        signed_effect = effect_value
    elif expected_direction == "perturbed_gt_control":
        signed_effect = -effect_value
    else:
        signed_effect = abs(effect_value)

    t_stat, p_value = stats.ttest_rel(control, perturbed)

    n = len(differences)
    sem = stats.sem(differences)
    t_critical = stats.t.ppf(0.975, df=n - 1)
    ci_low = mean_difference - t_critical * sem
    ci_high = mean_difference + t_critical * sem

    return {
        "n": int(n),
        "n_excluded_missing": int(n_excluded_missing),
        "excluded_participants": excluded_participants,
        "moyenne_control": float(control.mean()),
        "moyenne_perturbed": float(perturbed.mean()),
        "difference_moyenne_control_minus_perturbed": mean_difference,
        "cohen_dz": float(cohen_dz),
        "effect_metric": effect_metric,
        "effect_value": float(effect_value),
        "effect_threshold": float(min_effect),
        "expected_direction": expected_direction,
        "t": float(t_stat),
        "p_descriptif": float(p_value),
        "ci95_difference_low": float(ci_low),
        "ci95_difference_high": float(ci_high),
        "valide": bool(signed_effect >= min_effect),
    }
