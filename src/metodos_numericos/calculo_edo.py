"""Métodos propios del 2.º hemiciclo: Diferenciación O(h^2), Integración Compuesta y EDO (Euler, Heun, RK4)."""
from __future__ import annotations
from typing import Callable
import numpy as np


def derivacion_finita_o2(y: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Estima primera y segunda derivada con diferencias finitas de orden O(h^2)."""
    f = np.asarray(y, dtype=float)
    n = f.size
    if h <= 0 or n < 4:
        raise ValueError("Se requieren al menos 4 muestras y h > 0 para diferencias O(h^2).")

    df = np.empty(n, dtype=float)
    d2f = np.empty(n, dtype=float)

    # Progresivas O(h^2) en los dos primeros nodos
    df[0] = (-3.0 * f[0] + 4.0 * f[1] - f[2]) / (2.0 * h)
    df[1] = (f[2] - f[0]) / (2.0 * h)
    # Regresivas O(h^2) en el resto (causales para operación en tiempo real)
    for i in range(2, n):
        df[i] = (3.0 * f[i] - 4.0 * f[i - 1] + f[i - 2]) / (2.0 * h)

    # Segunda derivada O(h^2)
    d2f[0] = (2.0 * f[0] - 5.0 * f[1] + 4.0 * f[2] - f[3]) / (h ** 2)
    d2f[1] = (f[2] - 2.0 * f[1] + f[0]) / (h ** 2)
    d2f[2] = (f[3] - 2.0 * f[2] + f[1]) / (h ** 2)
    for i in range(3, n):
        d2f[i] = (2.0 * f[i] - 5.0 * f[i - 1] + 4.0 * f[i - 2] - f[i - 3]) / (h ** 2)

    return df, d2f


def trapecio_compuesto(y: np.ndarray, h: float) -> float:
    """Regla del Trapecio Compuesta con error global O(h^2)."""
    f = np.asarray(y, dtype=float)
    if h <= 0 or f.size < 2:
        raise ValueError("Trapecio compuesto requiere h > 0 y al menos 2 muestras.")
    return float((h / 2.0) * (f[0] + 2.0 * np.sum(f[1:-1]) + f[-1]))


def simpson_13_compuesto(y: np.ndarray, h: float) -> float:
    """Regla de Simpson 1/3 Compuesta O(h^4) (usa Simpson 3/8 en los últimos 3 subintervalos si N es impar)."""
    f = np.asarray(y, dtype=float)
    m = f.size - 1
    if h <= 0 or m < 2:
        raise ValueError("Simpson requiere h > 0 y al menos 3 muestras (2 subintervalos).")
    if m % 2 == 0:
        return float((h / 3.0) * (f[0] + 4.0 * np.sum(f[1:-1:2]) + 2.0 * np.sum(f[2:-2:2]) + f[-1]))
    # Si m es impar y m >= 3: Simpson 1/3 hasta m-3 + Simpson 3/8 en los últimos 3 subintervalos
    if m == 3:
        return float((3.0 * h / 8.0) * (f[0] + 3.0 * f[1] + 3.0 * f[2] + f[3]))
    f_par = f[:-3]
    i_13 = (h / 3.0) * (f_par[0] + 4.0 * np.sum(f_par[1:-1:2]) + 2.0 * np.sum(f_par[2:-2:2]) + f_par[-1])
    i_38 = (3.0 * h / 8.0) * (f[-4] + 3.0 * f[-3] + 3.0 * f[-2] + f[-1])
    return float(i_13 + i_38)


def euler_edo(
    f_edo: Callable[[float, float], float],
    t_grid: np.ndarray,
    y0: float,
) -> tuple[np.ndarray, int]:
    """Método de Euler explícito (orden global O(h)). Devuelve (solución, evaluaciones de f)."""
    t = np.asarray(t_grid, dtype=float)
    if t.size < 2:
        raise ValueError("La malla temporal debe tener al menos 2 puntos.")
    y = np.empty(t.size, dtype=float)
    y[0] = float(y0)
    evals = 0
    for i in range(t.size - 1):
        h = t[i + 1] - t[i]
        y[i + 1] = y[i] + h * float(f_edo(t[i], y[i]))
        evals += 1
    return y, evals


def heun_edo(
    f_edo: Callable[[float, float], float],
    t_grid: np.ndarray,
    y0: float,
) -> tuple[np.ndarray, int]:
    """Método de Heun / RK2 (predictor-corrector, orden global O(h^2))."""
    t = np.asarray(t_grid, dtype=float)
    if t.size < 2:
        raise ValueError("La malla temporal debe tener al menos 2 puntos.")
    y = np.empty(t.size, dtype=float)
    y[0] = float(y0)
    evals = 0
    for i in range(t.size - 1):
        h = t[i + 1] - t[i]
        k1 = float(f_edo(t[i], y[i]))
        y_pred = y[i] + h * k1
        k2 = float(f_edo(t[i + 1], y_pred))
        y[i + 1] = y[i] + 0.5 * h * (k1 + k2)
        evals += 2
    return y, evals


def rk4_edo(
    f_edo: Callable[[float, float], float],
    t_grid: np.ndarray,
    y0: float,
) -> tuple[np.ndarray, int]:
    """Método clásico de Runge-Kutta de 4.º orden (orden global O(h^4))."""
    t = np.asarray(t_grid, dtype=float)
    if t.size < 2:
        raise ValueError("La malla temporal debe tener al menos 2 puntos.")
    y = np.empty(t.size, dtype=float)
    y[0] = float(y0)
    evals = 0
    for i in range(t.size - 1):
        h = t[i + 1] - t[i]
        ti, yi = t[i], y[i]
        k1 = float(f_edo(ti, yi))
        k2 = float(f_edo(ti + 0.5 * h, yi + 0.5 * h * k1))
        k3 = float(f_edo(ti + 0.5 * h, yi + 0.5 * h * k2))
        k4 = float(f_edo(ti + h, yi + h * k3))
        y[i + 1] = yi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        evals += 4
    return y, evals
