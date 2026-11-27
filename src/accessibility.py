import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score


def decode_content(
    features: np.ndarray,
    labels: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> float:
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    classifier = LogisticRegression(max_iter=1000)

    scores = cross_val_score(
        classifier,
        features,
        labels,
        cv=cv,
        scoring="accuracy",
    )

    return float(scores.mean())


def permutation_pvalue(
    features: np.ndarray,
    labels: np.ndarray,
    observed: float,
    n_permutations: int = 500,
    seed: int = 42,
) -> float:
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations)

    for i in range(n_permutations):
        shuffled_labels = rng.permutation(labels)

        null[i] = decode_content(
            features,
            shuffled_labels,
            seed=seed,
        )

    return float(
        (np.sum(null >= observed) + 1)
        / (n_permutations + 1)
    )


def accessibility_report(
    pre_ping: np.ndarray,
    post_ping: np.ndarray,
    labels: np.ndarray,
    n_permutations: int = 500,
) -> dict:
    pre_score = decode_content(pre_ping, labels)
    post_score = decode_content(post_ping, labels)

    return {
        "decodage_pre_ping": pre_score,
        "p_pre_ping": permutation_pvalue(
            pre_ping,
            labels,
            pre_score,
            n_permutations,
        ),
        "decodage_post_ping": post_score,
        "p_post_ping": permutation_pvalue(
            post_ping,
            labels,
            post_score,
            n_permutations,
        ),
        "chance": 1.0 / len(np.unique(labels)),
    }


def behavior_link(
    post_ping_strength: np.ndarray,
    behavior: np.ndarray,
) -> dict:
    spearman_r, p_value = stats.spearmanr(
        post_ping_strength,
        behavior,
    )

    return {
        "spearman_r": float(spearman_r),
        "p": float(p_value),
    }


def discordant_ping_contrast(
    df: pd.DataFrame,
    value_col: str = "decodage",
) -> pd.DataFrame:
    required = {"ping", value_col}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Colonnes manquantes : {sorted(missing)}"
        )

    return (
        df.groupby("ping")[value_col]
        .agg(["mean", "std", "count"])
    )
