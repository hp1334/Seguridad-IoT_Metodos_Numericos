"""Módulo de aritmética de punto flotante (IEEE 754) y cuantificación de errores."""
from __future__ import annotations
import math
import numpy as np


def epsilon_maquina() -> float:
    """Calcula el épsilon de máquina en precisión doble por bisección iterativa."""
    eps = 1.0
    while 1.0 + eps * 0.5 > 1.0:
        eps *= 0.5
    return eps


def error_absoluto(actual, anterior) -> float:
    """Calcula E_a = ||actual - anterior||_2 para escalares o vectores."""
    a = np.asarray(actual, dtype=float)
    b = np.asarray(anterior, dtype=float)
    return float(np.linalg.norm(a - b))


def error_relativo_porcentual(actual, anterior) -> float:
    """Calcula epsilon_a (%) = (||actual - anterior||_2 / ||actual||_2) * 100."""
    a = np.asarray(actual, dtype=float)
    norma = float(np.linalg.norm(a))
    if norma == 0.0:
        return math.nan
    return (error_absoluto(actual, anterior) / norma) * 100.0


def error_verdadero(estimado, referencia) -> tuple[float, float]:
    """Devuelve (E_t, epsilon_t_pct) respecto a un valor de referencia conocido."""
    est = np.asarray(estimado, dtype=float)
    ref = np.asarray(referencia, dtype=float)
    et = float(np.linalg.norm(ref - est))
    norma_ref = float(np.linalg.norm(ref))
    et_pct = math.nan if norma_ref == 0.0 else (et / norma_ref) * 100.0
    return et, et_pct


def filtro_mediana(serie: np.ndarray, ventana: int = 5) -> np.ndarray:
    """Filtro no lineal de mediana móvil para suprimir picos impulsivos (HC-SR04)."""
    arr = np.asarray(serie, dtype=float)
    if ventana < 1 or ventana % 2 == 0:
        raise ValueError("La ventana del filtro de mediana debe ser un entero impar positivo.")
    if arr.size == 0:
        raise ValueError("La serie de entrada no puede estar vacía.")
    pad = ventana // 2
    ext = np.pad(arr, (pad, pad), mode="edge")
    salida = np.empty_like(arr)
    for i in range(arr.size):
        salida[i] = float(np.median(ext[i:i + ventana]))
    return salida


def suavizado_ema(serie: np.ndarray, alpha: float = 0.30) -> np.ndarray:
    """Suavizado exponencial y_k = alpha*x_k + (1 - alpha)*y_{k-1} para RSSI (ESP32 WIDS)."""
    arr = np.asarray(serie, dtype=float)
    if not (0.0 < alpha <= 1.0):
        raise ValueError("El factor alpha de EMA debe pertenecer a (0, 1].")
    if arr.size == 0:
        raise ValueError("La serie de entrada no puede estar vacía.")
    out = np.empty_like(arr)
    out[0] = arr[0]
    for k in range(1, arr.size):
        out[k] = alpha * arr[k] + (1.0 - alpha) * out[k - 1]
    return out
