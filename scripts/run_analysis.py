from pathlib import Path

import pandas as pd

from src.analysis import fit_memory_model

DATA = Path("data/demo/demo_trials.csv")
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
result = fit_memory_model(df)

with open(RESULTS / "mixed_model_summary.txt", "w", encoding="utf-8") as file:
    file.write(str(result.summary()))
