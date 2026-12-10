"""Modelo de propagación radioeléctrica log-distancia y calibración RF (Router D-Link + ESP32 WIDS)."""
from __future__ import annotations
import math
import numpy as np
from src.metodos_numericos.ajuste_interpolacion import minimos_cuadrados_polinomial, evaluar_ols


def rssi_log_distancia(d: float | np.ndarray, pt: float = 0.0, pl0: float = 40.0,
                       n: float = 2.8, d0: float = 1.0, alpha_abs: float = 0.0) -> float | np.ndarray:
    """Modelo log-distancia con atenuación lineal opcional:
    RSSI(d) = P_t - PL_0 - 10 * n * log10(d / d_0) - alpha_abs * d
    """
    d_arr = np.asarray(d, dtype=float)
    if np.any(d_arr <= 0):
        raise ValueError("La distancia d debe ser estrictamente positiva.")
    res = pt - pl0 - 10.0 * n * np.log10(d_arr / d0) - alpha_abs * d_arr
    return float(res) if np.ndim(d) == 0 else res


def funcion_calibracion_n(n_val: float, rssi_ref: float, d_ref: float,
                          pt: float = 0.0, pl0: float = 40.0, d0: float = 1.0,
                          alpha_abs: float = 0.0) -> float:
    """f(n) = P_t - PL_0 - 10*n*log10(d_ref/d_0) - alpha_abs*d_ref - RSSI_ref = 0."""
    return pt - pl0 - 10.0 * n_val * math.log10(d_ref / d0) - alpha_abs * d_ref - rssi_ref


def derivada_calibracion_n(n_val: float, d_ref: float, d0: float = 1.0) -> float:
    """f'(n) = -10 * log10(d_ref / d_0)."""
    return -10.0 * math.log10(d_ref / d0)


def funcion_distancia_impl(d: float, rssi_medido: float, n: float,
                           pt: float = 0.0, pl0: float = 40.0, d0: float = 1.0,
                           alpha_abs: float = 0.141585) -> float:
    """Ecuación implícita no lineal en d cuando existe absorción lineal alpha_abs > 0."""
    if d <= 0:
        raise ValueError("d debe ser positiva.")
    return pt - pl0 - 10.0 * n * math.log10(d / d0) - alpha_abs * d - rssi_medido


def derivada_distancia_impl(d: float, n: float, alpha_abs: float = 0.141585) -> float:
    """f'(d) = -10*n / (d * ln(10)) - alpha_abs < 0 para d > 0."""
    if d <= 0:
        raise ValueError("d debe ser positiva.")
    return -10.0 * n / (d * math.log(10.0)) - alpha_abs


def invertir_rssi_directo(rssi: float | np.ndarray, n: float,
                          pt: float = 0.0, pl0: float = 40.0, d0: float = 1.0) -> float | np.ndarray:
    """Inversión directa cuando alpha_abs = 0: d = d0 * 10^((Pt - PL0 - RSSI)/(10*n))."""
    if n <= 0:
        raise ValueError("El exponente de propagación n debe ser positivo.")
    r = np.asarray(rssi, dtype=float)
    d = d0 * (10.0 ** ((pt - pl0 - r) / (10.0 * n)))
    return float(d) if np.ndim(rssi) == 0 else d


def calibrar_log_distancia_ols(distancias: np.ndarray, rssi_medidos: np.ndarray, d0: float = 1.0) -> dict:
    """Calibración conjunta de A = Pt - PL0 y n por Mínimos Cuadrados Ordinarios (Unidad 4).
    Linealización: RSSI(d) = A + (-10*n) * log10(d/d0)
    """
    d = np.asarray(distancias, dtype=float)
    r = np.asarray(rssi_medidos, dtype=float)
    if np.any(d <= 0):
        raise ValueError("Todas las distancias de calibración deben ser positivas.")
    u = np.log10(d / d0)
    modelo = minimos_cuadrados_polinomial(u, r, grado=1)
    c0, c1 = modelo["coef_centrados"]
    u_bar = modelo["x_centro"]
    # RSSI = c0 + c1*(u - u_bar) = (c0 - c1*u_bar) + c1*u
    A_est = float(c0 - c1 * u_bar)
    n_est = float(-c1 / 10.0)
    return {
        "A_est": A_est,
        "n_est": n_est,
        "r2": modelo["r2"],
        "rmse_db": modelo["rmse"],
        "kappa_centrado": modelo["kappa_centrado"],
        "kappa_sin_centrar": modelo["kappa_sin_centrar"],
        "modelo_ols": modelo,
        "u": u,
        "rssi_hat": modelo["y_hat"],
    }


def analizar_trama_esp32(linea: str) -> tuple[str, int] | None:
    """Parser de tramas seriales del ESP32 WIDS: SNIFF,MAC,RSSI."""
    partes = str(linea).strip().split(",")
    if len(partes) != 3 or partes[0] != "SNIFF":
        return None
    mac = partes[1].strip().upper()
    try:
        rssi = int(partes[2].strip())
    except ValueError:
        return None
    if not (-128 <= rssi <= 0):
        return None
    return mac, rssi
