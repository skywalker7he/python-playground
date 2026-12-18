import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

rng = np.random.default_rng(123)
df = pd.DataFrame({"x": rng.normal(size=1000)})
errors = rng.normal(loc=0, scale=1, size=len(df))
df["y"] = 2 + 3 * df["x"] + errors

print(df.describe())

model = smf.ols("y ~ x", data=df).fit()
intervals = model.conf_int(alpha=0.05)
intervals.columns = ["95% CI lower", "95% CI upper"]
print("\nOLS regression coefficients")
print(pd.concat([model.params.rename("Estimate"), intervals], axis=1))

# Session information
from pathlib import Path

from session_info2 import session_info

info = session_info(dependencies=True)

# Display session information
print(info.format("text"))

# Export session information
Path("session-info.txt").write_text(
    info.format("text"),
    encoding="utf-8"
)