import numpy as np
import pandas as pd
from scipy import stats

GROUPS = ("plasticity_control", "plasticity_perturbed")


def delta_post(df: pd.DataFrame, value_col: str = "outcome") -> pd.DataFrame:
    required = {"participant", "plasticity", "contenu", value_col}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    means = (
        df.groupby(["participant", "plasticity", "contenu"])[value_col]
        .mean()
        .unstack("contenu")
    )

    out = pd.DataFrame({"delta": means["A"] - means["B"]})
    return out.reset_index()


def compare_plasticity(delta: pd.DataFrame) -> dict:
    wide = delta.pivot(
        index="participant", columns="plasticity", values="delta"
    ).dropna()

    for group in GROUPS:
        if group not in wide.columns:
            raise ValueError(f"Groupe manquant : {group}")

    control = wide["plasticity_control"].to_numpy()
    perturbed = wide["plasticity_perturbed"].to_numpy()
    diff = control - perturbed

    t, p = stats.ttest_rel(control, perturbed)
    d = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan

    return {
        "n": int(len(wide)),
        "delta_control": float(control.mean()),
        "delta_perturbed": float(perturbed.mean()),
        "t": float(t),
        "p": float(p),
        "cohen_dz": float(d),
    }


def validate_manipulation(
    df: pd.DataFrame,
    plasticity_col: str = "plasticity_index",
    group_col: str = "plasticity",
) -> dict:
    required = {plasticity_col, group_col}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    control = df.loc[df[group_col] == "plasticity_control", plasticity_col]
    perturbed = df.loc[df[group_col] == "plasticity_perturbed", plasticity_col]

    t, p = stats.ttest_ind(control, perturbed, equal_var=False)

    return {
        "moyenne_control": float(control.mean()),
        "moyenne_perturbed": float(perturbed.mean()),
        "t": float(t),
        "p": float(p),
        "valide": bool(p < 0.05),
    }
