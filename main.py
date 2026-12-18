import numpy as np
import pandas as pd

rng = np.random.default_rng(123)

df = pd.DataFrame({
    "x": rng.normal(size=1000)
})

print(df.describe())