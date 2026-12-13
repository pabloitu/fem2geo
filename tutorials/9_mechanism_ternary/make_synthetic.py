import numpy as np
import pandas as pd

# three faulting regimes, each a reference plane perturbed at random
rng = np.random.default_rng(9)
regimes = {
    "extension": [(0, 60, -90), (180, 55, -90), (20, 70, -60)],
    "strike-slip": [(30, 85, 0), (120, 80, 180), (40, 75, 20)],
    "compression": [(0, 30, 90), (180, 35, 90), (10, 45, 120)],
}
rows = []
for name, refs in regimes.items():
    for i in range(150):
        s, d, r = refs[rng.integers(len(refs))]
        rows.append({
            "regime": name,
            "strike1": (s + rng.normal(0, 15)) % 360,
            "dip1": np.clip(d + rng.normal(0, 8), 5, 90),
            "rake1": (r + rng.normal(0, 20) + 180) % 360 - 180,
            "mag": 4.0 + rng.exponential(1 / np.log(10)),
        })
pd.DataFrame(rows).round(2).to_csv("../data/mechanisms_synthetic.csv", index=False)
