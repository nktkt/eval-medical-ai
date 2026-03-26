"""Tests for match function."""

import pytest
from eval_medical_ai.match import (
    normalize_text, tokenize, ngrams, overlap_ratio, edit_distance,
    normalized_edit_distance, simple_stem, extract_features,
    MatchFunction, compute_multiplicity, compute_characteristic,
)
from eval_medical_ai.types import DiagnosisBag


class TestNormalize:
    def test_lowercase(self):
        assert normalize_text("Acute Pancreatitis") == "acute pancreatitis"

    def test_strip(self):
        assert normalize_text("  test  ") == "test"

    def test_punctuation(self):
        assert normalize_text("hello, world!") == "hello world"


class TestNgrams:
    def test_unigrams(self):
        assert ngrams(["a", "b", "c"], 1) == {("a",), ("b",), ("c",)}

    def test_bigrams(self):
        assert ngrams(["a", "b", "c"], 2) == {("a", "b"), ("b", "c")}

    def test_too_short(self):
        assert ngrams(["a"], 2) == set()


class TestOverlapRatio:
    def test_identical(self):
        assert overlap_ratio({"a", "b"}, {"a", "b"}) == 1.0

    def test_disjoint(self):
        assert overlap_ratio({"a"}, {"b"}) == 0.0

    def test_partial(self):
        assert overlap_ratio({"a", "b"}, {"b", "c"}) == 0.5

    def test_empty(self):
        assert overlap_ratio(set(), {"a"}) == 0.0


class TestEditDistance:
    def test_identical(self):
        assert edit_distance("test", "test") == 0

    def test_one_edit(self):
        assert edit_distance("cat", "bat") == 1

    def test_empty(self):
        assert edit_distance("", "abc") == 3


class TestMatchFunction:
    def test_exact_match(self):
        mf = MatchFunction(threshold=0.3)
        assert mf.match("acute pancreatitis", "acute pancreatitis")

    def test_similar_match(self):
        mf = MatchFunction(threshold=0.3)
        assert mf.match("pancreatitis acute", "acute pancreatitis")

    def test_no_match(self):
        mf = MatchFunction(threshold=0.5)
        assert not mf.match("pneumonia", "fracture")

    def test_score_range(self):
        mf = MatchFunction()
        score = mf.match_score("test diagnosis", "test diagnosis")
        assert 0 <= score <= 1


class TestMultiplicity:
    def test_perfect_bags(self):
        mf = MatchFunction(threshold=0.3)
        bag_a = DiagnosisBag.from_strings(["pneumonia", "bronchitis"])
        bag_e = DiagnosisBag.from_strings(["pneumonia", "bronchitis"])
        mu = compute_multiplicity(bag_a, bag_e, mf)
        assert mu >= 2  # At least exact matches

    def test_empty_bags(self):
        mf = MatchFunction()
        bag_a = DiagnosisBag.from_strings([])
        bag_e = DiagnosisBag.from_strings(["test"])
        assert compute_multiplicity(bag_a, bag_e, mf) == 0


class TestCharacteristic:
    def test_has_match(self):
        mf = MatchFunction(threshold=0.3)
        bag_a = DiagnosisBag.from_strings(["pneumonia"])
        bag_e = DiagnosisBag.from_strings(["pneumonia"])
        assert compute_characteristic(bag_a, bag_e, mf) == 1

    def test_no_match(self):
        mf = MatchFunction(threshold=0.99)
        bag_a = DiagnosisBag.from_strings(["xyz"])
        bag_e = DiagnosisBag.from_strings(["abc"])
        assert compute_characteristic(bag_a, bag_e, mf) == 0
