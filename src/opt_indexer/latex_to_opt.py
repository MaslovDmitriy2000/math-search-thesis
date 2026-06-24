"""LaTeX -> Operator Tree (OPT) - наша лёгкая реплика ядра Approach0.

Реплицируется основная идея ядра Approach0:
    LaTeX-формула -> sympy expression tree -> tokenized OPT-paths -> строка для BM25-индекса

Для индекса в pyserini/Lucene формула превращается в набор "слов"-подграфов
(parent_op-child_op-position), которые ловят структурные совпадения.

Параметры калибруются:
- какие глубины подграфов индексировать (1, 2, 3 уровня);
- как обращаться с переменными (canonicalize или сохранять);
- как обращаться с числовыми константами (бакетизировать или сохранять).

"""

from __future__ import annotations

from collections.abc import Iterable

from sympy import Symbol
from sympy.parsing.latex import parse_latex


def parse(latex: str):
    """LaTeX -> sympy expression. Может бросить sympy parse error."""
    return parse_latex(latex)


def _walk(expr, parent: str = "ROOT", depth: int = 0, max_depth: int = 3) -> Iterable[str]:
    """Обход sympy-дерева с генерацией структурных токенов.

    Каждый токен: "<parent_op>-<child_op>" или "<parent_op>-<symbol_name>".
    """
    if depth > max_depth:
        return

    op = type(expr).__name__
    yield f"{parent}-{op}"

    if hasattr(expr, "args") and expr.args:
        for child in expr.args:
            yield from _walk(child, parent=op, depth=depth + 1, max_depth=max_depth)
    elif isinstance(expr, Symbol):
        # листовой символ
        yield f"{op}-VAR"  # canonical: всё в VAR; альтернатива - yield f"{op}-{expr.name}"


def latex_to_opt_tokens(latex: str, max_depth: int = 3) -> list[str]:
    """LaTeX -> список структурных токенов для индексации в BM25.

    >>> tokens = latex_to_opt_tokens(r"\\frac{x}{y}")
    >>> "ROOT-Mul" in tokens or "ROOT-Pow" in tokens or len(tokens) > 0
    True

    Возвращает пустой список если sympy не смогла распарсить.
    """
    try:
        expr = parse(latex)
    except Exception:
        return []
    return list(_walk(expr, max_depth=max_depth))


def latex_to_opt_string(latex: str, max_depth: int = 3) -> str:
    """То же что latex_to_opt_tokens, но сразу строка для BM25."""
    return " ".join(latex_to_opt_tokens(latex, max_depth=max_depth))


if __name__ == "__main__":
    import sys

    examples = [
        r"\frac{x}{y}",
        r"\int_0^\infty e^{-x^2} dx",
        r"a^2 + 2ab + b^2",
        r"\sin^2 x + \cos^2 x = 1",
    ]
    for ex in examples:
        try:
            print(f"{ex!r:50} -> {latex_to_opt_string(ex)}")
        except Exception as e:  # noqa: BLE001
            print(f"{ex!r:50} -> ERROR: {e}", file=sys.stderr)
