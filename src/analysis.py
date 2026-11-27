import pandas as pd
import statsmodels.formula.api as smf

REQUIRED_COLUMNS = {
    "participant",
    "history",
    "support",
    "access",
    "delay",
    "outcome",
}


def fit_memory_model(df: pd.DataFrame):
    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    formula = "outcome ~ history * support * access * delay"

    model = smf.mixedlm(
        formula,
        df,
        groups=df["participant"],
    )

    return model.fit()
