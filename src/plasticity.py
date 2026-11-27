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

    means = (
        df.groupby(
            [
                "participant",
                "plasticity",
                "contenu",
            ]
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
) -> dict:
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

    wide = (
        delta.pivot(
            index="participant",
            columns="plasticity",
            values="delta",
        )
        .dropna()
    )

    for group in GROUPS:
        if group not in wide.columns:
            raise ValueError(
                f"Groupe manquant : {group}"
            )

    control = wide[
        "plasticity_control"
    ].to_numpy()

    perturbed = wide[
        "plasticity_perturbed"
    ].to_numpy()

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
) -> dict:
    required = {
        plasticity_col,
        group_col,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Colonnes manquantes : {sorted(missing)}"
        )

    control = df.loc[
        df[group_col] == "plasticity_control",
        plasticity_col,
    ].dropna()

    perturbed = df.loc[
        df[group_col] == "plasticity_perturbed",
        plasticity_col,
    ].dropna()

    if len(control) == 0 or len(perturbed) == 0:
        raise ValueError(
            "Chaque groupe doit contenir des observations."
        )

    t_stat, p_value = stats.ttest_ind(
        control,
        perturbed,
        equal_var=False,
    )

    return {
        "moyenne_control": float(control.mean()),
        "moyenne_perturbed": float(perturbed.mean()),
        "t": float(t_stat),
        "p": float(p_value),
        "valide": bool(p_value < 0.05),
    }
