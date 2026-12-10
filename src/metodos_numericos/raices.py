"""Métodos propios para resolución de ecuaciones no lineales (Bisección, Secante, Newton-Raphson)."""
from __future__ import annotations
import math
from typing import Callable
from .errores import error_absoluto, error_relativo_porcentual, error_verdadero


def _registrar(k: int, xk: float, fxk: float, x_prev: float | None, ref: float | None) -> dict:
    ea = math.nan if x_prev is None else error_absoluto(xk, x_prev)
    er = math.nan if x_prev is None else error_relativo_porcentual(xk, x_prev)
    et, et_pct = (math.nan, math.nan) if ref is None else error_verdadero(xk, ref)
    return {
        "k": k,
        "aprox": float(xk),
        "fx": float(fxk),
        "ea": ea,
        "er_pct": er,
        "et": et,
        "et_pct": et_pct,
    }


def biseccion(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-6,
    max_iter: int = 100,
    referencia: float | None = None,
) -> tuple[float, list[dict], int]:
    """Método de Bisección con orden de convergencia lineal (p = 1)."""
    if tol <= 0 or max_iter < 1 or a >= b:
        raise ValueError("Bisección: parámetros inválidos (requiere a < b, tol > 0, max_iter >= 1).")
    fa, fb = float(f(a)), float(f(b))
    evals = 2
    if fa * fb > 0:
        raise ValueError("Bisección: el intervalo [a, b] no presenta cambio de signo.")
    if fa == 0.0:
        return a, [_registrar(0, a, fa, None, referencia)], evals
    if fb == 0.0:
        return b, [_registrar(0, b, fb, None, referencia)], evals

    hist: list[dict] = []
    prev_m: float | None = None
    for k in range(1, max_iter + 1):
        m = 0.5 * (a + b)
        fm = float(f(m))
        evals += 1
        fila = _registrar(k, m, fm, prev_m, referencia)
        hist.append(fila)
        if abs(fm) <= 1e-15 or (prev_m is not None and fila["ea"] <= tol) or 0.5 * (b - a) <= tol:
            return m, hist, evals
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
        prev_m = m
    raise RuntimeError(f"Bisección no convergió en {max_iter} iteraciones.")


def secante(
    f: Callable[[float], float],
    x0: float,
    x1: float,
    tol: float = 1e-6,
    max_iter: int = 100,
    referencia: float | None = None,
) -> tuple[float, list[dict], int]:
    """Método de la Secante con orden superlineal (p ≈ 1.618) sin derivada explícita."""
    if tol <= 0 or max_iter < 1 or x0 == x1:
        raise ValueError("Secante: parámetros inválidos (x0 != x1, tol > 0, max_iter >= 1).")
    f0, f1 = float(f(x0)), float(f(x1))
    evals = 2
    hist: list[dict] = []
    for k in range(1, max_iter + 1):
        denom = f1 - f0
        if abs(denom) <= 1e-15:
            raise ZeroDivisionError("Secante: denominador nulo (pendiente horizontal).")
        x2 = x1 - f1 * (x1 - x0) / denom
        fx2 = float(f(x2))
        evals += 1
        if not (math.isfinite(x2) and math.isfinite(fx2)):
            raise ValueError("Secante: se obtuvo un valor no finito.")
        fila = _registrar(k, x2, fx2, x1, referencia)
        hist.append(fila)
        if fila["ea"] <= tol or abs(fx2) <= 1e-15:
            return x2, hist, evals
        x0, f0 = x1, f1
        x1, f1 = x2, fx2
    raise RuntimeError(f"Secante no convergió en {max_iter} iteraciones.")


def newton_raphson(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    tol: float = 1e-6,
    max_iter: int = 100,
    referencia: float | None = None,
) -> tuple[float, list[dict], int]:
    """Método de Newton-Raphson con orden cuadrático local (p = 2)."""
    if tol <= 0 or max_iter < 1:
        raise ValueError("Newton-Raphson: tolerancia o max_iter inválidos.")
    x = float(x0)
    evals = 0
    hist: list[dict] = []
    for k in range(1, max_iter + 1):
        fx = float(f(x))
        dfx = float(df(x))
        evals += 2
        if abs(dfx) <= 1e-15:
            raise ZeroDivisionError("Newton-Raphson: derivada nula o casi nula.")
        x_next = x - fx / dfx
        fx_next = float(f(x_next))
        evals += 1
        if not (math.isfinite(x_next) and math.isfinite(fx_next)):
            raise ValueError("Newton-Raphson: aproximación no finita.")
        fila = _registrar(k, x_next, fx_next, x, referencia)
        hist.append(fila)
        if fila["ea"] <= tol or abs(fx_next) <= 1e-15:
            return x_next, hist, evals
        x = x_next
    raise RuntimeError(f"Newton-Raphson no convergió en {max_iter} iteraciones.")
