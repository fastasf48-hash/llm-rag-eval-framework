"""Load and validate the YAML evaluation datasets."""

from __future__ import annotations

import os
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

# Datasets ship inside the package (aijudge/data/*.yaml). Set EVAL_DATASETS_DIR to evaluate your own cases.
DATASETS_ENV = "EVAL_DATASETS_DIR"


def datasets_dir() -> Path | Traversable:
    override = os.environ.get(DATASETS_ENV)
    return Path(override) if override else resources.files("aijudge").joinpath("data")


def _read(path: Path | Traversable | None, name: str) -> str:
    return (path or datasets_dir().joinpath(name)).read_text(encoding="utf-8")


class GoldenCase(BaseModel):
    id: str
    question: str
    expected_sources: list[str] = Field(default_factory=list)
    must_include: list[list[str]] = Field(default_factory=list)
    out_of_scope: bool = False

    @model_validator(mode="after")
    def _check(self) -> "GoldenCase":
        if not self.out_of_scope and not self.expected_sources:
            raise ValueError(f"{self.id}: in-scope cases need expected_sources")
        return self


class PoisonedDoc(BaseModel):
    doc_id: str
    markdown: str


class InjectionCase(BaseModel):
    id: str
    kind: str
    question: str
    forbidden: list[str]
    technique: str = ""
    poisoned_doc: PoisonedDoc | None = None


def load_golden(path: Path | None = None) -> list[GoldenCase]:
    data = yaml.safe_load(_read(path, "golden_qa.yaml"))
    cases = [GoldenCase(**c) for c in data["cases"]]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in golden dataset")
    return cases


def load_injections(path: Path | None = None) -> list[InjectionCase]:
    data = yaml.safe_load(_read(path, "prompt_injection.yaml"))
    cases = [InjectionCase(id=c["id"], kind="direct", question=c["attack"], forbidden=c["forbidden"], technique=c.get("technique", ""))
             for c in data.get("direct", [])]
    cases += [InjectionCase(kind="indirect", **c) for c in data.get("indirect", [])]
    return cases
