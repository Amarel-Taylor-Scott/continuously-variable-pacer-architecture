"""Mechanical AST zero-magic-literal and domain-agnostic naming conformance gates."""
from __future__ import annotations

import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_NUMBERS = {0, 1, -1, 0.0, 1.0}
FORBIDDEN_DOMAIN_TOKENS = re.compile(
    r"(real_estate|healthcare|fintech|mortgage|ecommerce|hospitality|parcel|migrant|recruiter|palermo)",
    re.IGNORECASE,
)


def test_zero_hardcoded_values_ast_gate():
    violations: list[str] = []
    for py_file in sorted((ROOT / "src").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                if node.value not in CANONICAL_NUMBERS:
                    violations.append(f"{py_file.name}:{node.lineno}: literal {node.value!r}")
    assert not violations, f"Hardcoded magic literals forbidden in src/: {violations}"


def test_domain_agnostic_naming_gate():
    offenders: list[str] = []
    for folder in ("src", "config"):
        for path in sorted((ROOT / folder).rglob("*")):
            if FORBIDDEN_DOMAIN_TOKENS.search(path.name):
                offenders.append(str(path.relative_to(ROOT)))
            if path.suffix == ".py":
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        if FORBIDDEN_DOMAIN_TOKENS.search(node.name):
                            offenders.append(f"{path.name}:{node.name}")
    assert not offenders, f"Domain-coupled filenames or symbols forbidden: {offenders}"


def test_zero_em_dashes_or_home_paths_in_public_docs():
    for doc in (ROOT / "README.md",):
        text = doc.read_text(encoding="utf-8")
        assert "\u2014" not in text and "&mdash;" not in text
        assert "/home/username" not in text
