"""Tests for variance analysis (Equations 11-14)."""

import math
import pytest

from eval_medical_ai.variance import compute_sigma_a, compute_sigma_e, analyze_variance


class TestSigmaA:
    def test_identical_values(self):
        assert compute_sigma_a([0.5, 0.5, 0.5], 0.5) == 0.0

    def test_known_sd(self):
        # SD of [2, 4, 4, 4, 5, 5, 7, 9] with mean 5 = sqrt(4) = 2
        vals = [2, 4, 4, 4, 5, 5, 7, 9]
        mean = sum(vals) / len(vals)
        sd = compute_sigma_a(vals, mean)
        assert abs(sd - math.sqrt(sum((v - mean)**2 for v in vals) / (len(vals) - 1))) < 1e-10

    def test_single_value(self):
        assert compute_sigma_a([0.5], 0.5) == 0.0


class TestSigmaE:
    def test_uniform_matrix(self):
        # All expert pairs have same value
        matrix = [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
        assert compute_sigma_e(matrix) == 0.0

    def test_too_small(self):
        assert compute_sigma_e([[0, 0.5], [0.5, 0]]) == 0.0

    def test_nonzero(self):
        matrix = [
            [0.0, 0.3, 0.7],
            [0.4, 0.0, 0.6],
            [0.2, 0.8, 0.0],
        ]
        result = compute_sigma_e(matrix)
        assert result > 0


class TestAnalyzeVariance:
    def test_experts_more_variable(self):
        ae = [0.5, 0.5, 0.5]  # Low variance
        ee = [
            [0.0, 0.2, 0.8],
            [0.3, 0.0, 0.9],
            [0.1, 0.7, 0.0],
        ]
        result = analyze_variance(ae, ee)
        # Experts have higher variance than AI-expert
        assert result.sigma_a == 0.0
        assert result.sigma_e > 0
