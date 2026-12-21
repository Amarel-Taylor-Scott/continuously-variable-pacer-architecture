"""Mechanical AST zero-magic-literal, domain-agnostic naming, and public hygiene conformance gates."""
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
            if (
                isinstance(node, ast.UnaryOp)
                and isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant)
                and isinstance(node.operand.value, (int, float))
                and not isinstance(node.operand.value, bool)
            ):
                if -node.operand.value not in CANONICAL_NUMBERS:
                    violations.append(f"{py_file.name}:{node.lineno}: literal {-node.operand.value!r}")
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, (int, float))
                and not isinstance(node.value, bool)
            ):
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


def test_zero_em_en_dashes_ollama_or_home_paths_in_public_docs():
    banned_home = "/" + "home" + "/"
    banned_local_daemon = "127.0.0.1:" + "11434"
    for doc_name in ("README.md", "SKILL.md", "llms.txt", "ATTRIBUTION_AND_PRIOR_ART.md"):
        doc = ROOT / doc_name
        assert doc.is_file(), f"Missing {doc_name}"
        text = doc.read_text(encoding="utf-8")
        assert "\u2014" not in text and "&mdash;" not in text, f"Em-dash in {doc_name}"
        assert "\u2013" not in text and "&ndash;" not in text, f"En-dash in {doc_name}"
        assert banned_home not in text, f"Local home path in {doc_name}"
        assert banned_local_daemon not in text, f"Local daemon reference in {doc_name}"
