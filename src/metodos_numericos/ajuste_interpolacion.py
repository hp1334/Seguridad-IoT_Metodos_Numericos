"""Métodos propios del 2.º hemiciclo: Mínimos Cuadrados, Lagrange, Newton y Spline Cúbico Natural."""
from __future__ import annotations
import numpy as np
from .sistemas_lineales import eliminacion_gaussiana, numero_condicion


def minimos_cuadrados_polinomial(x: np.ndarray, y: np.ndarray, grado: int = 1) -> dict:
    """Ajuste por Mínimos Cuadrados Ordinarios (OLS) resolviendo (V^T V) c = V^T y con Gauss propio."""
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    if xv.size != yv.size or xv.size <= grado or grado < 1:
        raise ValueError("Datos insuficientes o grado inválido para mínimos cuadrados.")

    # Centrado de variable para mejorar el condicionamiento de V^T V
    x_centro = float(np.mean(xv))
    xc = xv - x_centro
    V_sin_centrar = np.vander(xv, N=grado + 1, increasing=True)
    V = np.vander(xc, N=grado + 1, increasing=True)

    MtM = V.T @ V
    Mty = V.T @ yv
    coef_centrados = eliminacion_gaussiana(MtM, Mty)

    y_hat = V @ coef_centrados
    residuos = yv - y_hat
    ss_res = float(np.sum(residuos ** 2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    rmse = float(np.sqrt(ss_res / xv.size))

    return {
        "coef_centrados": coef_centrados,
        "x_centro": x_centro,
        "grado": grado,
        "y_hat": y_hat,
        "r2": r2,
        "rmse": rmse,
        "kappa_centrado": numero_condicion(MtM, norma=2),
        "kappa_sin_centrar": numero_condicion(V_sin_centrar.T @ V_sin_centrar, norma=2),
    }


def evaluar_ols(modelo: dict, x_eval: np.ndarray) -> np.ndarray:
    """Evalúa un polinomio OLS centrado en los puntos x_eval."""
    xc = np.asarray(x_eval, dtype=float) - modelo["x_centro"]
    V = np.vander(xc, N=modelo["grado"] + 1, increasing=True)
    return V @ modelo["coef_centrados"]


def interpolacion_lagrange(xn: np.ndarray, yn: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Polinomio interpolador de Lagrange implementado desde cero."""
    x_nodes = np.asarray(xn, dtype=float)
    y_nodes = np.asarray(yn, dtype=float)
    xe = np.asarray(x_eval, dtype=float)
    n = x_nodes.size
    if n != y_nodes.size or n < 2:
        raise ValueError("Lagrange requiere al menos 2 nodos con dimensiones iguales.")
    if np.unique(x_nodes).size != n:
        raise ValueError("Lagrange: los nodos x deben ser estrictamente distintos.")

    resultado = np.zeros_like(xe, dtype=float)
    for i in range(n):
        L_i = np.ones_like(xe, dtype=float)
        for j in range(n):
            if i != j:
                L_i *= (xe - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        resultado += y_nodes[i] * L_i
    return resultado


def diferencias_divididas_newton(xn: np.ndarray, yn: np.ndarray) -> np.ndarray:
    """Calcula la tabla de diferencias divididas de Newton y devuelve los coeficientes."""
    x_nodes = np.asarray(xn, dtype=float)
    y_nodes = np.asarray(yn, dtype=float)
    n = x_nodes.size
    if n != y_nodes.size or n < 2:
        raise ValueError("Newton requiere al menos 2 nodos de igual longitud.")
    if np.unique(x_nodes).size != n:
        raise ValueError("Newton: nodos x duplicados.")
    dd = y_nodes.copy()
    for j in range(1, n):
        dd[j:n] = (dd[j:n] - dd[j - 1:n - 1]) / (x_nodes[j:n] - x_nodes[0:n - j])
    return dd


def interpolacion_newton(xn: np.ndarray, yn: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Evalúa el polinomio interpolador de Newton mediante esquema de Horner anidado."""
    x_nodes = np.asarray(xn, dtype=float)
    dd = diferencias_divididas_newton(x_nodes, yn)
    xe = np.asarray(x_eval, dtype=float)
    n = dd.size
    p = np.full_like(xe, dd[-1], dtype=float)
    for k in range(n - 2, -1, -1):
        p = p * (xe - x_nodes[k]) + dd[k]
    return p


def spline_cubico_natural(xn: np.ndarray, yn: np.ndarray, x_eval: np.ndarray) -> tuple[np.ndarray, dict]:
    """Spline cúbico natural C^2 (segundas derivadas nulas en los extremos) con sistema tridiagonal propio."""
    x = np.asarray(xn, dtype=float)
    y = np.asarray(yn, dtype=float)
    xe = np.asarray(x_eval, dtype=float)
    n = x.size - 1
    if x.size != y.size or n < 2:
        raise ValueError("Spline cúbico natural requiere al menos 3 nodos.")
    h = np.diff(x)
    if np.any(h <= 0):
        raise ValueError("Los nodos x deben estar ordenados de forma estrictamente creciente.")

    # Sistema tridiagonal (n+1)x(n+1) para los coeficientes c_i (S''(x_i)/2)
    A = np.zeros((n + 1, n + 1), dtype=float)
    rhs = np.zeros(n + 1, dtype=float)
    A[0, 0] = 1.0
    A[n, n] = 1.0
    for i in range(1, n):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2.0 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        rhs[i] = 3.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])

    c = eliminacion_gaussiana(A, rhs)
    a = y[:-1].copy()
    b = (y[1:] - y[:-1]) / h - h * (2.0 * c[:-1] + c[1:]) / 3.0
    d = (c[1:] - c[:-1]) / (3.0 * h)

    # Evaluación por tramos
    out = np.empty_like(xe, dtype=float)
    idx = np.clip(np.searchsorted(x, xe, side="right") - 1, 0, n - 1)
    dx = xe - x[idx]
    out = a[idx] + b[idx] * dx + c[idx] * (dx ** 2) + d[idx] * (dx ** 3)
    return out, {"a": a, "b": b, "c": c[:-1], "d": d, "kappa_sistema": numero_condicion(A, norma=np.inf)}
