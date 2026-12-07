"""Quét tĩnh mã tự cài Chương 1 và Chương 2 (risks.md R7, RULES.md mục 3).

Hai chương này là nơi đề yêu cầu tự cài phép toán ma trận, nên `src/` của
chúng không được dùng `@`, `np.dot`, `np.matmul`, `np.linalg`, `scipy.linalg`,
`sklearn`, `torch`, `jax`.  Chương 5 và 6 dùng ngoại lệ có điều kiện sau
Chương 1 (RULES.md mục 3) nên không nằm trong danh sách quét.
"""
import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCAN_DIRS = [ROOT / "chapters" / "ch1_linear_algebra" / "src",
             ROOT / "chapters" / "ch2_vector_spaces" / "src"]
FORBIDDEN_MODULES = ("numpy.linalg", "scipy.linalg", "sklearn", "torch", "jax")


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _violations(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.MatMult):
            yield node.lineno, "toán tử @"
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(FORBIDDEN_MODULES):
                    yield node.lineno, f"import {alias.name}"
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(FORBIDDEN_MODULES):
            yield node.lineno, f"from {node.module} import ..."
        if isinstance(node, ast.Attribute):
            root, _, rest = (_dotted(node) or "").partition(".")
            if root in ("np", "numpy") and (rest.startswith("linalg") or rest in ("dot", "matmul")):
                yield node.lineno, f"{root}.{rest}"
            if root == "scipy" and rest.startswith("linalg"):
                yield node.lineno, f"{root}.{rest}"
            if node.attr == "dot" and root not in ("np", "numpy"):
                yield node.lineno, ".dot(...)"


@pytest.mark.parametrize("directory", SCAN_DIRS, ids=lambda d: d.parent.name)
def test_no_forbidden_calls(directory):
    files = sorted(directory.rglob("*.py"))
    assert files, f"Không tìm thấy mã tự cài trong {directory}"          # chống "xanh giả"
    bad = [f"{f.relative_to(ROOT)}:{line}: {what}" for f in files for line, what in _violations(f)]
    assert not bad, "Dùng hàm/toán tử bị cấm trong phần tự cài:\n" + "\n".join(bad)


def test_scanner_catches_known_violations(tmp_path):
    sample = tmp_path / "bad.py"
    sample.write_text("import numpy as np\nC = A@B\nD = np.linalg.inv(A)\nE = A.dot(B)\n"
                      "@decorator\ndef f():\n    return '@'\n", encoding="utf-8")
    found = [what for _, what in _violations(sample)]
    assert found.count("toán tử @") == 1 and "np.linalg.inv" in found and ".dot(...)" in found
