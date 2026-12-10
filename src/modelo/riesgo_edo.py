"""Modelo de Ecuación Diferencial Ordinaria (EDO) del índice de riesgo R(t) en Raspberry Pi 5.
    dR/dt = -lambda * R(t) + S(t),   R(0) = 0
Incluye solución analítica cerrada para el perfil de validación S_ref(t) = S0 * (1 - exp(-beta*t)).
"""
from __future__ import annotations
import math
import numpy as np


def entrada_analitica_S(t: float | np.ndarray, S0: float = 0.85, beta: float = 0.35) -> float | np.ndarray:
    """Perfil de amenaza suave S_ref(t) = S0 * (1 - exp(-beta * t)) para validación exacta."""
    return S0 * (1.0 - np.exp(-beta * np.asarray(t, dtype=float)))


def integral_analitica_S(T: float, S0: float = 0.85, beta: float = 0.35) -> float:
    """Integral exacta E_exacta = int_0^T S0*(1 - exp(-beta*t)) dt."""
    return float(S0 * (T - (1.0 - math.exp(-beta * T)) / beta))


def solucion_analitica_edo_riesgo(
    t: float | np.ndarray,
    lam: float = 0.5,
    S0: float = 0.85,
    beta: float = 0.35,
    R0: float = 0.0,
) -> np.ndarray:
    """Solución analítica exacta de dR/dt + lam*R = S0*(1 - exp(-beta*t)), R(0) = R0."""
    tv = np.asarray(t, dtype=float)
    if abs(lam - beta) < 1e-12:
        raise ValueError("Caso resonante lam == beta no parametrizado en esta fórmula.")
    c1 = S0 / lam
    c2 = S0 / (lam - beta)
    c3 = R0 - c1 + c2
    return c1 - c2 * np.exp(-beta * tv) + c3 * np.exp(-lam * tv)


def construir_f_edo_desde_serie(t_grid: np.ndarray, S_grid: np.ndarray, lam: float = 0.5):
    """Construye la función f(t, R) = -lam * R + S(t) interpolando linealmente S(t) entre muestras."""
    t_arr = np.asarray(t_grid, dtype=float)
    S_arr = np.asarray(S_grid, dtype=float)

    def f_edo(t: float, R: float) -> float:
        s_val = float(np.interp(t, t_arr, S_arr))
        return -lam * R + s_val

    return f_edo
