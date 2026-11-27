from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path("data/demo/demo_trials.csv")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

rows = []

for participant in range(1, 11):
    for history in ["A", "B"]:
        for support in ["S0", "S1"]:
            for access in ["none", "tms", "ping"]:
                for delay in [0.5, 1.5, 3.0]:
                    effect = 0.0

                    if history == "A":
                        effect += 0.4
                    if support == "S1":
                        effect -= 0.3
                    if access == "ping":
                        effect += 0.2

                    rows.append({
                        "participant": participant,
                        "history": history,
                        "support": support,
                        "access": access,
                        "delay": delay,
                        "outcome": effect + rng.normal(0, 1),
                    })

pd.DataFrame(rows).to_csv(OUTPUT, index=False)
print(f"Créé : {OUTPUT}")
