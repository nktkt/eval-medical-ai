"""Match function M for determining if two diagnosis strings refer to the same diagnosis.

Section 3.2: The match function M : F → B predicts whether a pair of diagnoses
(d^A, d^E) should be considered a match. The paper uses a meta-model with 17 features.

We implement:
1. Linguistic features: unigram/bigram/stem/lemma overlap ratios, edit distance, POS overlap
2. Embedding similarity: cosine similarity placeholders
3. Exact/normalized string matching
4. Configurable composite match function

Multiplicity μ and characteristic χ (Eq. 9-10):
  μ(D^A, D^E) = Σ_p Σ_q M(d^A_p, d^E_q)        (Eq. 9)
  χ(D^A, D^E) = 1 if μ(D^A, D^E) > 0 else 0     (Eq. 10)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from eval_medical_ai.types import Diagnosis, DiagnosisBag


def normalize_text(text: str) -> str:
    """Normalize diagnosis text: lowercase, strip, remove extra whitespace."""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """Simple whitespace tokenizer on normalized text."""
    return normalize_text(text).split()


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    """Extract n-grams from token list."""
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def overlap_ratio(set_a: set, set_b: set) -> float:
    """Intersection / min(|A|, |B|). Returns 0 if either is empty."""
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / min(len(set_a), len(set_b))


def edit_distance(s1: str, s2: str) -> int:
    """Levenshtein edit distance."""
    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            if s1[i - 1] == s2[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def normalized_edit_distance(s1: str, s2: str) -> float:
    """Edit distance normalized by max length."""
    s1n = normalize_text(s1)
    s2n = normalize_text(s2)
    max_len = max(len(s1n), len(s2n))
    if max_len == 0:
        return 0.0
    return edit_distance(s1n, s2n) / max_len


def simple_stem(word: str) -> str:
    """Very basic English stemmer (suffix removal)."""
    for suffix in ["ation", "tion", "sion", "ment", "ness", "itis", "osis", "emia",
                    "ical", "ious", "eous", "ible", "able", "ally", "ling", "ing", "ive",
                    "ous", "ful", "ity", "ism", "ist", "ure", "ate", "ize", "ise",
                    "ed", "er", "ly", "al", "ic", "es", "ty", "ry"]:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


@dataclass
class MatchFeatures:
    """17 features used by the meta-model match function (Section 3.2)."""

    # Linguistic similarity ratios (6 features)
    unigram_overlap: float = 0.0
    bigram_overlap: float = 0.0
    stem_overlap: float = 0.0
    lemma_overlap: float = 0.0  # simplified as stem for MVP
    pos_overlap: float = 0.0  # simplified
    edit_dist: float = 0.0

    # Text embedding similarities (3 features)
    cosine_sim_giga: float = 0.0
    cosine_sim_bergamot: float = 0.0
    cosine_sim_arctic: float = 0.0

    # LLM direct prompting (5 features)
    llm_phi4: float = 0.0
    llm_llama3: float = 0.0
    llm_vikhr: float = 0.0
    llm_qwen: float = 0.0
    llm_gigachat: float = 0.0

    # RAG+ICD dictionary (2 features)
    rag_vikhr: float = 0.0
    rag_qwen: float = 0.0

    # Label (for training)
    label: int | None = None


def extract_features(d_a: str, d_e: str) -> MatchFeatures:
    """Extract the 17 match features for a diagnosis pair.

    Uses linguistic features only (LLM/embedding features require external models).
    """
    tokens_a = tokenize(d_a)
    tokens_b = tokenize(d_e)

    uni_a, uni_b = set(tokens_a), set(tokens_b)
    bi_a, bi_b = ngrams(tokens_a, 2), ngrams(tokens_b, 2)
    stem_a = {simple_stem(t) for t in tokens_a}
    stem_b = {simple_stem(t) for t in tokens_b}

    return MatchFeatures(
        unigram_overlap=overlap_ratio(uni_a, uni_b),
        bigram_overlap=overlap_ratio(bi_a, bi_b),
        stem_overlap=overlap_ratio(stem_a, stem_b),
        lemma_overlap=overlap_ratio(stem_a, stem_b),
        pos_overlap=0.0,
        edit_dist=normalized_edit_distance(d_a, d_e),
    )


class MatchFunction:
    """Composite match function M(d^A, d^E) → {0, 1}.

    Default: threshold-based on linguistic features.
    Can be replaced with a trained meta-model (e.g., LightGBM).
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def match(self, d_a: str, d_e: str) -> bool:
        """Determine if two diagnosis strings match."""
        features = extract_features(d_a, d_e)
        score = self._score(features)
        return score >= self.threshold

    def match_score(self, d_a: str, d_e: str) -> float:
        """Return continuous match score in [0, 1]."""
        return self._score(extract_features(d_a, d_e))

    def _score(self, f: MatchFeatures) -> float:
        """Weighted combination of available features."""
        weights = {
            "unigram": 0.25,
            "stem": 0.30,
            "edit": 0.25,
            "bigram": 0.20,
        }
        score = (
            weights["unigram"] * f.unigram_overlap
            + weights["stem"] * f.stem_overlap
            + weights["edit"] * (1.0 - f.edit_dist)
            + weights["bigram"] * f.bigram_overlap
        )
        return score


def compute_multiplicity(
    bag_a: DiagnosisBag,
    bag_e: DiagnosisBag,
    match_fn: MatchFunction,
) -> int:
    """Compute μ(D^A, D^E) = Σ_p Σ_q M(d^A_p, d^E_q)  (Eq. 9)."""
    count = 0
    for d_a in bag_a.diagnoses:
        for d_e in bag_e.diagnoses:
            if match_fn.match(d_a.text, d_e.text):
                count += 1
    return count


def compute_characteristic(
    bag_a: DiagnosisBag,
    bag_e: DiagnosisBag,
    match_fn: MatchFunction,
) -> int:
    """Compute χ(D^A, D^E) = 1{μ(D^A, D^E) > 0}  (Eq. 10)."""
    return 1 if compute_multiplicity(bag_a, bag_e, match_fn) > 0 else 0
