"""RPAD and RRAD metrics (Section 3.1, Equations 1-8).

Pairwise metrics:
  P_AE@k = Σ μ(D_i^A, D_i^E) / (n·k²)          (Eq. 1)
  R_AE@k = Σ χ(D_i^A, D_i^E) / n                (Eq. 2)

Optimistic relative metrics:
  P_opt@k = max P_AE@k / min P_EE'@k             (Eq. 3)
  R_opt@k = max R_AE@k / min R_EE'@k             (Eq. 4)

Average relative metrics:
  P_avg@k = mean(P_AE@k) / mean(P_EE'@k)        (Eq. 5)
  R_avg@k = mean(R_AE@k) / mean(R_EE'@k)        (Eq. 6)

RPAD and RRAD (with hardness H ∈ [0,1]):
  RPAD@k = ((1-H)·max P_AE + H·mean P_AE) / ((1-H)·min P_EE + H·mean P_EE)   (Eq. 7)
  RRAD@k = ((1-H)·max R_AE + H·mean R_AE) / ((1-H)·min R_EE + H·mean R_EE)   (Eq. 8)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from eval_medical_ai.match import MatchFunction, compute_multiplicity, compute_characteristic
from eval_medical_ai.types import Case, DiagnosisBag


@dataclass
class PairwiseScores:
    """Pairwise precision and recall between algorithm and each expert."""

    precision_ae: list[float] = field(default_factory=list)  # P_{AE_i}@k per expert
    recall_ae: list[float] = field(default_factory=list)     # R_{AE_i}@k per expert
    precision_ee: list[float] = field(default_factory=list)  # P_{E_iE_j}@k per expert pair
    recall_ee: list[float] = field(default_factory=list)     # R_{E_iE_j}@k per expert pair


@dataclass
class RelativeMetrics:
    """Complete RPAD/RRAD metrics result."""

    # Pairwise
    p_ae_per_expert: list[float] = field(default_factory=list)
    r_ae_per_expert: list[float] = field(default_factory=list)
    p_ee_per_pair: list[float] = field(default_factory=list)
    r_ee_per_pair: list[float] = field(default_factory=list)

    # Optimistic (Eq. 3-4)
    p_opt: float = 0.0
    r_opt: float = 0.0

    # Average (Eq. 5-6)
    p_avg: float = 0.0
    r_avg: float = 0.0

    # RPAD/RRAD (Eq. 7-8)
    rpad: float = 0.0
    rrad: float = 0.0

    # Parameters
    k: int = 0
    hardness: float = 0.0

    def summary(self) -> dict:
        return {
            "RPAD@k": round(self.rpad, 4),
            "RRAD@k": round(self.rrad, 4),
            "P_opt@k": round(self.p_opt, 4),
            "R_opt@k": round(self.r_opt, 4),
            "P_avg@k": round(self.p_avg, 4),
            "R_avg@k": round(self.r_avg, 4),
            "k": self.k,
            "H": self.hardness,
        }


class RPADCalculator:
    """Compute RPAD/RRAD metrics from a set of cases.

    Each case has: algorithm diagnoses, z expert diagnoses, all as bags of size k.
    """

    def __init__(self, match_fn: MatchFunction | None = None):
        self.match_fn = match_fn or MatchFunction()

    def compute_pairwise_precision(
        self, cases: list[Case], bag_a_key: str, bag_b_key: str,
        bag_a_idx: int = -1, bag_b_idx: int = -1,
    ) -> float:
        """P_XY@k = Σ μ(D_i^X, D_i^Y) / (n·k²)  (Eq. 1 generalized)."""
        n = len(cases)
        if n == 0:
            return 0.0

        total_mu = 0
        k = None
        for case in cases:
            bag_a = self._get_bag(case, bag_a_key, bag_a_idx)
            bag_b = self._get_bag(case, bag_b_key, bag_b_idx)
            if k is None:
                k = bag_a.k
            mu = compute_multiplicity(bag_a, bag_b, self.match_fn)
            total_mu += mu

        if k is None or k == 0:
            return 0.0
        return total_mu / (n * k * k)

    def compute_pairwise_recall(
        self, cases: list[Case], bag_a_key: str, bag_b_key: str,
        bag_a_idx: int = -1, bag_b_idx: int = -1,
    ) -> float:
        """R_XY@k = Σ χ(D_i^X, D_i^Y) / n  (Eq. 2 generalized)."""
        n = len(cases)
        if n == 0:
            return 0.0

        total_chi = 0
        for case in cases:
            bag_a = self._get_bag(case, bag_a_key, bag_a_idx)
            bag_b = self._get_bag(case, bag_b_key, bag_b_idx)
            chi = compute_characteristic(bag_a, bag_b, self.match_fn)
            total_chi += chi

        return total_chi / n

    def compute(self, cases: list[Case], hardness: float = 0.0) -> RelativeMetrics:
        """Compute full RPAD/RRAD metrics.

        Args:
            cases: List of cases, each with algorithm and expert bags.
            hardness: H ∈ [0,1]. 0=optimistic, 1=average.

        Returns:
            RelativeMetrics with all computed values.
        """
        if not cases:
            return RelativeMetrics()

        z = cases[0].num_experts
        k = cases[0].algorithm_bag.k

        # Algorithm-Expert pairwise (Eq. 1-2)
        p_ae = []
        r_ae = []
        for e in range(z):
            p = self.compute_pairwise_precision(cases, "algorithm", "expert", bag_b_idx=e)
            r = self.compute_pairwise_recall(cases, "algorithm", "expert", bag_b_idx=e)
            p_ae.append(p)
            r_ae.append(r)

        # Expert-Expert pairwise (for normalization baseline)
        p_ee = []
        r_ee = []
        for i in range(z):
            for j in range(z):
                if i == j:
                    continue
                p = self.compute_pairwise_precision(cases, "expert", "expert", bag_a_idx=i, bag_b_idx=j)
                r = self.compute_pairwise_recall(cases, "expert", "expert", bag_a_idx=i, bag_b_idx=j)
                p_ee.append(p)
                r_ee.append(r)

        # Optimistic (Eq. 3-4)
        min_p_ee = min(p_ee) if p_ee else 1.0
        min_r_ee = min(r_ee) if r_ee else 1.0
        max_p_ae = max(p_ae) if p_ae else 0.0
        max_r_ae = max(r_ae) if r_ae else 0.0
        p_opt = max_p_ae / min_p_ee if min_p_ee > 0 else 0.0
        r_opt = max_r_ae / min_r_ee if min_r_ee > 0 else 0.0

        # Average (Eq. 5-6)
        mean_p_ae = sum(p_ae) / len(p_ae) if p_ae else 0.0
        mean_r_ae = sum(r_ae) / len(r_ae) if r_ae else 0.0
        mean_p_ee = sum(p_ee) / len(p_ee) if p_ee else 1.0
        mean_r_ee = sum(r_ee) / len(r_ee) if r_ee else 1.0
        p_avg = mean_p_ae / mean_p_ee if mean_p_ee > 0 else 0.0
        r_avg = mean_r_ae / mean_r_ee if mean_r_ee > 0 else 0.0

        # RPAD/RRAD (Eq. 7-8)
        H = hardness
        rpad_num = (1 - H) * max_p_ae + H * mean_p_ae
        rpad_den = (1 - H) * min_p_ee + H * mean_p_ee
        rrad_num = (1 - H) * max_r_ae + H * mean_r_ae
        rrad_den = (1 - H) * min_r_ee + H * mean_r_ee
        rpad = rpad_num / rpad_den if rpad_den > 0 else 0.0
        rrad = rrad_num / rrad_den if rrad_den > 0 else 0.0

        return RelativeMetrics(
            p_ae_per_expert=p_ae,
            r_ae_per_expert=r_ae,
            p_ee_per_pair=p_ee,
            r_ee_per_pair=r_ee,
            p_opt=p_opt,
            r_opt=r_opt,
            p_avg=p_avg,
            r_avg=r_avg,
            rpad=rpad,
            rrad=rrad,
            k=k,
            hardness=hardness,
        )

    def _get_bag(self, case: Case, key: str, idx: int = -1) -> DiagnosisBag:
        if key == "algorithm":
            return case.algorithm_bag
        elif key == "expert":
            return case.expert_bags[idx]
        raise ValueError(f"Unknown bag key: {key}")
