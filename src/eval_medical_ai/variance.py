"""Expert variance analysis (Section 4.3, Equations 11-14).

σ^A_R — unbiased SD of algorithm-expert recall (Eq. 11)
σ^E_R — average unbiased SD of expert-expert recall (Eq. 12)
σ^A_κ — unbiased SD of algorithm-expert Cohen's κ (Eq. 13)
σ^E_κ — average unbiased SD of expert-expert Cohen's κ (Eq. 14)
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class VarianceResult:
    """Variance analysis results."""

    sigma_a: float = 0.0   # σ^A: SD of algorithm-expert metrics
    sigma_e: float = 0.0   # σ^E: average SD of expert-expert metrics
    ratio: float = 0.0     # σ^E / σ^A (>1 means experts vary more than AI)


def compute_sigma_a(
    values_per_expert: list[float],
    mean_value: float,
) -> float:
    """Eq. 11: σ^A_R = sqrt(1/(z-1) Σ(R_{AE_i} - R̄_{AE})²)

    Unbiased SD of algorithm-to-expert metric values.
    """
    z = len(values_per_expert)
    if z < 2:
        return 0.0
    variance = sum((v - mean_value) ** 2 for v in values_per_expert) / (z - 1)
    return math.sqrt(variance)


def compute_sigma_e(
    pairwise_values: list[list[float]],
) -> float:
    """Eq. 12: σ^E_R = (1/z) Σ_i sqrt(1/(z-2) Σ_{j≠i} (R_{E_iE_j} - R̄_{E_iE})²)

    Average unbiased SD of expert-expert metric values.

    Args:
        pairwise_values: z×z matrix where [i][j] = metric between expert i and j.
                         Diagonal entries are ignored.
    """
    z = len(pairwise_values)
    if z < 3:
        return 0.0

    sigmas = []
    for i in range(z):
        values = [pairwise_values[i][j] for j in range(z) if j != i]
        mean_val = sum(values) / len(values) if values else 0.0
        if len(values) < 2:
            sigmas.append(0.0)
            continue
        variance = sum((v - mean_val) ** 2 for v in values) / (len(values) - 1)
        sigmas.append(math.sqrt(variance))

    return sum(sigmas) / len(sigmas) if sigmas else 0.0


def analyze_variance(
    ae_values: list[float],
    ee_matrix: list[list[float]],
) -> VarianceResult:
    """Full variance analysis comparing algorithm-expert vs expert-expert variability."""
    mean_ae = sum(ae_values) / len(ae_values) if ae_values else 0.0
    s_a = compute_sigma_a(ae_values, mean_ae)
    s_e = compute_sigma_e(ee_matrix)
    ratio = s_e / s_a if s_a > 0 else float("inf") if s_e > 0 else 0.0

    return VarianceResult(sigma_a=s_a, sigma_e=s_e, ratio=ratio)
