# How to Evaluate Medical AI — RPAD/RRAD Implementation

> **Unofficial implementation** of ["How to Evaluate Medical AI"](https://arxiv.org/abs/2509.11941) (Kopanichuk et al., AIRI, 2025).

## What This Implements

**RPAD** (Relative Precision of Algorithmic Diagnostics) and **RRAD** (Relative Recall of Algorithmic Diagnostics) — evaluation metrics that compare AI diagnostic outputs against **multiple expert opinions** rather than a single reference, normalizing for inter-expert disagreement.

### Core Equations

```
Pairwise (Eq 1-2):
  P_AE@k = Σ μ(D^A, D^E) / (n·k²)     R_AE@k = Σ χ(D^A, D^E) / n

Relative (Eq 7-8):
  RPAD@k = ((1-H)·max P_AE + H·mean P_AE) / ((1-H)·min P_EE + H·mean P_EE)
  RRAD@k = ((1-H)·max R_AE + H·mean R_AE) / ((1-H)·min R_EE + H·mean R_EE)

Match (Eq 9-10):
  μ(D^A, D^E) = Σ_p Σ_q M(d^A_p, d^E_q)     χ = 1{μ > 0}
```

**Key insight**: RPAD/RRAD > 1.0 means the AI agrees with experts *more* than experts agree with each other.

### Included

- **Match function** with linguistic features (unigram/bigram/stem overlap, edit distance)
- **Multiplicity μ and characteristic χ** (Eq 9-10)
- **Pairwise P_AE, R_AE** (Eq 1-2)
- **Optimistic P_opt, R_opt** (Eq 3-4)
- **Average P_avg, R_avg** (Eq 5-6)
- **RPAD/RRAD with hardness H** (Eq 7-8)
- **Variance analysis σ^A vs σ^E** (Eq 11-14)
- CLI demo

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

```python
from eval_medical_ai.types import Case, DiagnosisBag
from eval_medical_ai.metrics import RPADCalculator
from eval_medical_ai.match import MatchFunction

cases = [Case("case_1",
    DiagnosisBag.from_strings(["pneumonia", "bronchitis"]),
    [DiagnosisBag.from_strings(["pneumonia", "asthma"]),
     DiagnosisBag.from_strings(["bronchitis", "copd"]),
     DiagnosisBag.from_strings(["pneumonia", "bronchitis"])])]

calc = RPADCalculator(MatchFunction(threshold=0.4))
result = calc.compute(cases, hardness=0.5)
print(result.summary())
```

```bash
eval-medical-ai demo --hardness 0.5
```

## Testing

```bash
pytest tests/ -v
```

## Limitations

- Match function uses linguistic features only (LLM/embedding features require external models)
- Paper's meta-model trained with AutoGluon/LightGBM on 4,833 samples not included
- 360 medical dialogue dataset not included

## License

Apache 2.0 — Unofficial implementation.
