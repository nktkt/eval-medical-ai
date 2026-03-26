"""Core data types for the evaluation framework."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Diagnosis:
    """A single diagnosis string (a 'bag element')."""

    text: str

    def __eq__(self, other):
        if isinstance(other, Diagnosis):
            return self.text == other.text
        return False

    def __hash__(self):
        return hash(self.text)


@dataclass
class DiagnosisBag:
    """A bag of k diagnoses D = [d_1, ..., d_k] for one case."""

    diagnoses: list[Diagnosis] = field(default_factory=list)

    @property
    def k(self) -> int:
        return len(self.diagnoses)

    @classmethod
    def from_strings(cls, texts: list[str]) -> DiagnosisBag:
        return cls([Diagnosis(t) for t in texts])


@dataclass
class Case:
    """A single medical case C_i with algorithm output and expert outputs."""

    case_id: str
    algorithm_bag: DiagnosisBag  # D_i^A = A(C_i)
    expert_bags: list[DiagnosisBag]  # [D_i^{E_1}, ..., D_i^{E_z}]

    @property
    def num_experts(self) -> int:
        return len(self.expert_bags)
