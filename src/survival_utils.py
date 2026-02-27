import numpy as np
import pandas as pd

def hazard_to_survival(hazard: np.ndarray) -> np.ndarray:
    """Convert hazards h_t into survival S_t = Π_{i<=t} (1 - h_i)."""
    h = np.clip(np.asarray(hazard, dtype=float), 0.0, 1.0)
    return np.cumprod(1.0 - h)

def score_to_survival_curve(scores: pd.Series, horizons=(1, 2, 3)) -> pd.DataFrame:
    """Presentation helper: treat score as constant hazard; return P(event within 30/60/90d)."""
    out = {}
    for k in horizons:
        h = np.clip(scores.values, 0, 1)
        out[f"p_cease_within_{30*k}d"] = 1 - (1 - h) ** k
    return pd.DataFrame(out, index=scores.index)
