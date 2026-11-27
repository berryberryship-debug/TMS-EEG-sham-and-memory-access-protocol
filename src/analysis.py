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

PRIMARY_COLUMNS = {
    "participant",
    "contenu",
    "condition",
    "site",
    "delai",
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


def fit_primary_model(df: pd.DataFrame):
    missing = PRIMARY_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    formula = "outcome ~ C(contenu) * C(condition) * C(site) * delai"

    model = smf.mixedlm(
        formula,
        df,
        groups=df["participant"],
    )

    return model.fit()


def interaction_terms(result) -> pd.DataFrame:
    params = result.params
    pvalues = result.pvalues

    rows = [
        {"terme": name, "coef": params[name], "p": pvalues[name]}
        for name in params.index
        if "contenu" in name and ":" in name
    ]

    return pd.DataFrame(rows)
