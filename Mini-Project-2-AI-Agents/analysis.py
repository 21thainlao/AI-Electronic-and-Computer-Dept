# Log-linear regression on METR Time Horizon 1.1 data (50% horizon, minutes).
# Data source: https://metr.org/assets/benchmark_results_1_1.yaml
# Includes each model that set a new record at release, GPT-4o to Claude Opus 4.6.
# Estimates above 16 hours are excluded: METR calls them unreliable.
from datetime import date
from math import log2
DATA = [
    ("GPT-4o", date(2024, 5, 13), 7.0),
    ("Claude 3.5 Sonnet", date(2024, 6, 20), 11.4),
    ("o1-preview", date(2024, 9, 12), 20.3),
    ("Claude 3.5 Sonnet (new)", date(2024, 10, 22), 20.5),
    ("o1", date(2024, 12, 5), 38.8),
    ("Claude 3.7 Sonnet", date(2025, 2, 24), 60.4),
    ("o3", date(2025, 4, 16), 119.7),
    ("GPT-5", date(2025, 8, 7), 203.0),
    ("Gemini 3 Pro", date(2025, 11, 18), 224.3),
    ("Claude Opus 4.5", date(2025, 11, 24), 293.0),
    ("GPT-5.2", date(2025, 12, 11), 352.2),
    ("Claude Opus 4.6", date(2026, 2, 5), 718.8),
]
def fit(data=DATA):
    x = [(d - data[0][1]).days for _, d, _ in data]
    y = [log2(m) for *_, m in data]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    slope = sum((a-mx)*(b-my) for a, b in zip(x, y)) / sum((a-mx)**2 for a in x)
    icpt = my - slope * mx
    r2 = 1 - sum((b-icpt-slope*a)**2 for a, b in zip(x, y)) / sum((b-my)**2 for b in y)
    return 1 / slope, r2, icpt
if __name__ == "__main__":
    doubling, r2, _ = fit()
    print(f"Doubling time: {doubling:.0f} days; R^2 = {r2:.3f}; n = {len(DATA)}")
    print(f"Growth GPT-4o to Opus 4.6: {DATA[-1][2]/DATA[0][2]:.0f}x")
