"""Tests for RPAD/RRAD metrics (Equations 1-8)."""

import pytest
from eval_medical_ai.types import Case, DiagnosisBag
from eval_medical_ai.match import MatchFunction
from eval_medical_ai.metrics import RPADCalculator


def _make_cases_perfect():
    """Cases where algorithm perfectly matches all experts."""
    return [
        Case("c1",
             DiagnosisBag.from_strings(["pneumonia"]),
             [DiagnosisBag.from_strings(["pneumonia"]),
              DiagnosisBag.from_strings(["pneumonia"])]),
    ]


def _make_cases_partial():
    """Cases with partial agreement."""
    return [
        Case("c1",
             DiagnosisBag.from_strings(["pneumonia", "bronchitis"]),
             [DiagnosisBag.from_strings(["pneumonia", "asthma"]),
              DiagnosisBag.from_strings(["bronchitis", "copd"])]),
    ]


class TestPairwisePrecision:
    def test_perfect_match(self):
        calc = RPADCalculator(MatchFunction(threshold=0.3))
        cases = _make_cases_perfect()
        p = calc.compute_pairwise_precision(cases, "algorithm", "expert", bag_b_idx=0)
        assert p > 0

    def test_empty_cases(self):
        calc = RPADCalculator()
        assert calc.compute_pairwise_precision([], "algorithm", "expert", bag_b_idx=0) == 0.0


class TestPairwiseRecall:
    def test_perfect_match(self):
        calc = RPADCalculator(MatchFunction(threshold=0.3))
        cases = _make_cases_perfect()
        r = calc.compute_pairwise_recall(cases, "algorithm", "expert", bag_b_idx=0)
        assert r == 1.0

    def test_empty(self):
        calc = RPADCalculator()
        assert calc.compute_pairwise_recall([], "algorithm", "expert", bag_b_idx=0) == 0.0


class TestRPAD:
    def test_compute_returns_result(self):
        calc = RPADCalculator(MatchFunction(threshold=0.3))
        cases = _make_cases_partial()
        result = calc.compute(cases, hardness=0.0)
        assert result.k == 2
        assert result.hardness == 0.0

    def test_h0_is_optimistic(self):
        calc = RPADCalculator(MatchFunction(threshold=0.3))
        cases = _make_cases_partial()
        result = calc.compute(cases, hardness=0.0)
        # At H=0, RPAD = max(P_AE) / min(P_EE) = P_opt
        assert abs(result.rpad - result.p_opt) < 1e-10

    def test_h1_is_average(self):
        calc = RPADCalculator(MatchFunction(threshold=0.3))
        cases = _make_cases_partial()
        result = calc.compute(cases, hardness=1.0)
        # At H=1, RPAD = mean(P_AE) / mean(P_EE) = P_avg
        assert abs(result.rpad - result.p_avg) < 1e-10

    def test_rrad_h0_is_optimistic(self):
        calc = RPADCalculator(MatchFunction(threshold=0.3))
        cases = _make_cases_partial()
        result = calc.compute(cases, hardness=0.0)
        assert abs(result.rrad - result.r_opt) < 1e-10

    def test_summary(self):
        calc = RPADCalculator(MatchFunction(threshold=0.3))
        result = calc.compute(_make_cases_perfect(), hardness=0.5)
        s = result.summary()
        assert "RPAD@k" in s
        assert "RRAD@k" in s
        assert "k" in s

    def test_three_experts(self):
        cases = [Case("c1",
                       DiagnosisBag.from_strings(["dx1", "dx2", "dx3"]),
                       [DiagnosisBag.from_strings(["dx1", "dx2", "dx3"]),
                        DiagnosisBag.from_strings(["dx1", "dx2", "dx4"]),
                        DiagnosisBag.from_strings(["dx1", "dx3", "dx5"])])]
        calc = RPADCalculator(MatchFunction(threshold=0.3))
        result = calc.compute(cases, hardness=0.0)
        assert len(result.p_ae_per_expert) == 3
        # Expert-expert pairs: 3*2=6
        assert len(result.p_ee_per_pair) == 6
