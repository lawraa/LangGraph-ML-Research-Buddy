from __future__ import annotations

from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

_METRIC_HINTS = (
    "reward",
    "return",
    "loss",
    "accuracy",
    "success",
    "value",
    "kl",
    "entropy",
    "episode",
    "step",
)


def _summarize(df: pd.DataFrame) -> dict:
    out: dict = {"n_rows": int(len(df)), "columns": list(df.columns)}
    detected = [c for c in df.columns if any(h in c.lower() for h in _METRIC_HINTS)]
    out["detected_metrics"] = detected
    stats = {}
    for c in detected:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if s.empty:
            continue
        stats[c] = {
            "mean": float(s.mean()),
            "std": float(s.std()) if len(s) > 1 else 0.0,
            "min": float(s.min()),
            "max": float(s.max()),
            "final": float(s.iloc[-1]),
            "first": float(s.iloc[0]),
            "n": int(len(s)),
        }
    out["summary_stats"] = stats

    # Stability / suspicious pattern heuristics
    flags = []
    for c, st in stats.items():
        if "reward" in c.lower() or "return" in c.lower():
            # explosive growth or implausible plateau
            if st["max"] > 0 and st["std"] / (abs(st["mean"]) + 1e-9) > 1.5:
                flags.append(f"{c}: high relative std (possible instability)")
            if abs(st["final"] - st["max"]) < 1e-6 and st["max"] > 10 * (abs(st["first"]) + 1e-6):
                flags.append(f"{c}: final == max and grew >10x (possible reward exploit)")
        if "loss" in c.lower() and st["final"] > st["first"]:
            flags.append(f"{c}: loss did not decrease overall")
    out["heuristic_flags"] = flags
    return out


@tool
def analyze_csv_log(abs_path: str) -> dict:
    """Parse a CSV training log and return per-column summary stats + stability flags."""
    p = Path(abs_path).expanduser().resolve()
    if not p.exists():
        return {"error": f"file not found: {abs_path}"}
    try:
        df = pd.read_csv(p)
    except Exception as exc:
        return {"error": f"could not parse {abs_path}: {exc}"}
    summary = _summarize(df)
    summary["source_file"] = str(p)
    return summary
