"""Tests for core types."""

import pytest
from eval_medical_ai.types import Diagnosis, DiagnosisBag, Case


class TestDiagnosisBag:
    def test_from_strings(self):
        bag = DiagnosisBag.from_strings(["a", "b", "c"])
        assert bag.k == 3
        assert bag.diagnoses[0].text == "a"

    def test_empty(self):
        bag = DiagnosisBag()
        assert bag.k == 0


class TestCase:
    def test_num_experts(self):
        case = Case("c1",
                     DiagnosisBag.from_strings(["dx1"]),
                     [DiagnosisBag.from_strings(["dx1"]),
                      DiagnosisBag.from_strings(["dx2"])])
        assert case.num_experts == 2
