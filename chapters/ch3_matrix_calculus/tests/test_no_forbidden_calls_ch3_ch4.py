"""Quét tĩnh `src/` của Chương 3 và Chương 4 (risks.md R7, RULES.md mục 3).

Dùng lại bộ quét của Chương 1.  Hai chương này được dùng toán tử @ theo ngoại lệ có điều kiện
sau Chương 1, nên lỗi "toán tử @" được bỏ qua; mọi lỗi còn lại (np.linalg, scipy.linalg,
sklearn, torch, jax, .dot) vẫn bị chặn.  Thêm hai luật riêng:
  Chương 3 không được nhập sympy (SymPy chỉ là oracle trong tests/).
  Chương 4 không được nhập scipy (scipy.stats chỉ là oracle trong tests/).
"""
import ast
import pathlib

import pytest

from chapters.ch1_linear_algebra.tests.test_no_forbidden_calls import _violations

ROOT = pathlib.Path(__file__).resolve().parents[3]
EXTRA_FORBIDDEN = {
    ROOT / "chapters" / "ch3_matrix_calculus" / "src": ("sympy",),
    ROOT / "chapters" / "ch4_probability" / "src": ("scipy", "sympy"),
}


def _imports(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from ((node.lineno, alias.name) for alias in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            yield node.lineno, node.module


@pytest.mark.parametrize("directory", list(EXTRA_FORBIDDEN), ids=lambda d: d.parent.name)
def test_no_forbidden_calls(directory):
    files = sorted(directory.rglob("*.py"))
    assert files, f"Không tìm thấy mã tự cài trong {directory}"
    bad = [f"{f.relative_to(ROOT)}:{line}: {what}" for f in files
           for line, what in _violations(f) if what != "toán tử @"]
    bad += [f"{f.relative_to(ROOT)}:{line}: import {module}" for f in files
            for line, module in _imports(f) if module.split(".")[0] in EXTRA_FORBIDDEN[directory]]
    assert not bad, "Dùng hàm hoặc thư viện bị cấm trong phần tự cài:\n" + "\n".join(bad)
