"""Генератор эквивалентных переписываний (rewrites) формул.

Исследование устойчивости к эквивалентным переписываниям. Через sympy создаётся N
семантически эквивалентных вариантов разной формы:

1. Канонизация (sympy -> str без simplify)
2. Перестановка коммутативных операндов (Add, Mul)
3. Переименование переменных (x -> t, y -> s)
4. Алгебраические упрощения (через sympy.expand / factor / simplify)
5. Эквивалентные подстановки (a/b -> a*b**-1 и т.д.)

Использование:
    from src.opt_indexer.rewrites import generate_rewrites
    variants = generate_rewrites(r"\\frac{x}{y}", n=5)
    # [{'kind': 'canonical', 'latex': 'x/y'},
    #  {'kind': 'inverse_form', 'latex': 'x*y**(-1)'},
    #  ...]
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

import sympy
from sympy import Add, Mul, Symbol
from sympy.parsing.latex import parse_latex


@dataclass
class Rewrite:
    kind: str
    expr_str: str        # sympy str representation
    latex: str           # эквивалент в latex (sympy.latex(expr))
    note: str = ""

    def to_dict(self) -> dict:
        return {"kind": self.kind, "expr_str": self.expr_str, "latex": self.latex, "note": self.note}


def _safe_parse(latex: str):
    try:
        return parse_latex(latex)
    except Exception:
        return None


def _canonical(expr) -> Rewrite | None:
    try:
        return Rewrite("canonical", str(expr), sympy.latex(expr), "sympy default str")
    except Exception:
        return None


def _expanded(expr) -> Rewrite | None:
    try:
        e = sympy.expand(expr)
        if e == expr:
            return None
        return Rewrite("expanded", str(e), sympy.latex(e), "sympy.expand")
    except Exception:
        return None


def _factored(expr) -> Rewrite | None:
    try:
        e = sympy.factor(expr)
        if e == expr:
            return None
        return Rewrite("factored", str(e), sympy.latex(e), "sympy.factor")
    except Exception:
        return None


def _simplified(expr) -> Rewrite | None:
    try:
        e = sympy.simplify(expr)
        if e == expr:
            return None
        return Rewrite("simplified", str(e), sympy.latex(e), "sympy.simplify")
    except Exception:
        return None


def _trig_expanded(expr) -> Rewrite | None:
    try:
        e = sympy.expand_trig(expr)
        if e == expr:
            return None
        return Rewrite("trig_expanded", str(e), sympy.latex(e), "sympy.expand_trig")
    except Exception:
        return None


def _renamed(expr, rng: random.Random) -> Rewrite | None:
    """Переименовать переменные. x -> t, y -> s, etc."""
    try:
        atoms = list(expr.atoms(Symbol))
        if not atoms:
            return None
        # Канонический pool новых имён
        pool = ["t", "s", "u", "v", "w", "p", "q", "r"]
        rng.shuffle(pool)
        # Только если переменных <= 5
        if len(atoms) > 5:
            return None
        subs = {}
        used_names = set()
        for i, sym in enumerate(atoms):
            if i >= len(pool):
                return None
            new = pool[i]
            if new in used_names or new == sym.name:
                continue
            subs[sym] = Symbol(new)
            used_names.add(new)
        if not subs:
            return None
        e = expr.subs(subs)
        return Rewrite("renamed", str(e), sympy.latex(e), f"renamed via {subs}")
    except Exception:
        return None


def _commutative_swap(expr, rng: random.Random) -> Rewrite | None:
    """Перестановка операндов в Add/Mul на верхнем уровне."""
    try:
        if isinstance(expr, (Add, Mul)) and len(expr.args) >= 2:
            args = list(expr.args)
            # перетусуем
            for _ in range(3):
                rng.shuffle(args)
                if list(args) != list(expr.args):
                    break
            new_expr = expr.func(*args, evaluate=False)
            return Rewrite("commutative_swap", str(new_expr),
                           sympy.latex(new_expr), "swapped Add/Mul args")
    except Exception:
        pass
    return None


def _power_form(expr) -> Rewrite | None:
    """a/b -> a*b**(-1) (если в выражении есть деление)."""
    try:
        # sympy уже представляет a/b как Mul(a, Pow(b, -1)). Оригинальная LaTeX-форма
        # \frac уже распаршена в это. Чтобы получить "обратную" строку - посмотрим
        # как sympy сам выводит в str:
        s = str(expr)
        if "/" in s and "**(-1)" not in s:
            # получаем форму без / используя перевёрнутый Pow
            forced = sympy.Mul(*[arg for arg in expr.args]) if isinstance(expr, Mul) else expr
            alt_latex = sympy.latex(forced, mul_symbol="dot")
            return Rewrite("power_form", str(forced), alt_latex, "x/y -> x*y**(-1)")
    except Exception:
        pass
    return None


def generate_rewrites(latex: str, n: int = 5, seed: int = 42) -> list[Rewrite]:
    """Сгенерировать до n эквивалентных переписываний для формулы.

    Возвращает только те варианты, которые получились разной формы (не равны canonical).
    """
    expr = _safe_parse(latex)
    if expr is None:
        return []

    rng = random.Random(seed)
    candidates: list[Rewrite | None] = [
        _canonical(expr),
        _expanded(expr),
        _factored(expr),
        _simplified(expr),
        _trig_expanded(expr),
        _renamed(expr, rng),
        _commutative_swap(expr, rng),
        _power_form(expr),
    ]
    # Убрать None и дубликаты по latex-strings
    out: list[Rewrite] = []
    seen_latex: set[str] = set()
    for r in candidates:
        if r is None:
            continue
        # очистить лишние пробелы для дедупа
        norm = re.sub(r"\s+", "", r.latex)
        if norm in seen_latex:
            continue
        seen_latex.add(norm)
        out.append(r)
    return out[:n]


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    examples = [
        r"\frac{x}{y}",
        r"a^2 + 2 a b + b^2",
        r"\sin^2 x + \cos^2 x",
        r"x \cdot y + y \cdot z + z \cdot x",
        r"\int_0^\infty e^{-x^2} dx",
    ]
    for ex in examples:
        print(f"\n=== {ex} ===")
        rewrites = generate_rewrites(ex, n=8)
        for r in rewrites:
            print(f"  [{r.kind:18}] {r.latex:60s} ({r.note})")
