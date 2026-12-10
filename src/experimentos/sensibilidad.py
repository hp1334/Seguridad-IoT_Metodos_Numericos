"""Análisis de sensibilidad (Requisito 3).
Varía de forma controlada tres parámetros físicos y numéricos, diferenciando explícitamente:
  (A) Condicionamiento del problema: sensibilidad al ruido RSSI (sigma_RSSI) y a la geometría de
      anclas (desplazamiento hacia colinealidad -> crecimiento de kappa(M)).
  (B) Estabilidad del algoritmo: variación del tamaño de paso h en Euler vs. Heun vs. RK4
      (Euler se vuelve inestable para h > 2/lambda, mientras RK4 mantiene estabilidad hasta h < 2.785/lambda)
      y oscilación de Runge en interpolación de Lagrange frente a Spline cúbico natural.
"""
from __future__ import annotations
import numpy as np
from src.modelo.propagacion import rssi_log_distancia, invertir_rssi_directo
from src.modelo.trilateracion import ensamblar_trilateracion
from src.modelo.riesgo_edo import entrada_analitica_S, solucion_analitica_edo_riesgo
from src.metodos_numericos.sistemas_lineales import eliminacion_gaussiana, gauss_seidel
from src.metodos_numericos.calculo_edo import euler_edo, heun_edo, rk4_edo


def sensibilidad_ruido_rssi(
    sigmas_db: list[float] | None = None,
    n_rep: int = 200,
    semilla: int = 42,
) -> list[dict]:
    """Parámetro 1 (Condicionamiento ante perturbación de entrada): sigma_RSSI de 0.0 a 4.0 dB."""
    if sigmas_db is None:
        sigmas_db = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    rng = np.random.default_rng(semilla)
    anclas = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    pos_real = np.array([4.0, 7.5])
    d_reales = np.linalg.norm(anclas - pos_real, axis=1)
    n_true = 2.872799
    rssi_limpio = rssi_log_distancia(d_reales, pt=0.0, pl0=40.0, n=n_true, d0=1.0)

    filas = []
    for sig in sigmas_db:
        errores = []
        for _ in range(n_rep):
            ruido = rng.normal(0.0, sig, size=4) if sig > 0 else np.zeros(4)
            d_est = invertir_rssi_directo(rssi_limpio + ruido, n=n_true, pt=0.0, pl0=40.0, d0=1.0)
            tril = ensamblar_trilateracion(anclas, d_est)
            pos_est = eliminacion_gaussiana(tril["M"], tril["C"])
            errores.append(float(np.linalg.norm(pos_est - pos_real)))
        err_arr = np.asarray(errores)
        filas.append({
            "sigma_db": sig,
            "error_medio_m": float(np.mean(err_arr)),
            "error_std_m": float(np.std(err_arr)),
            "error_p95_m": float(np.percentile(err_arr, 95)),
            "error_max_m": float(np.max(err_arr)),
        })
    return filas


def sensibilidad_geometria_anclas(
    desplazamientos_y: list[float] | None = None,
    sigma_db: float = 1.0,
    n_rep: int = 200,
    semilla: int = 42,
) -> list[dict]:
    """Parámetro 2 (Condicionamiento del problema): aplastamiento del recinto 10 x Y_max (Y_max -> 0.5 m).
    Al acercarse a la colinealidad, kappa_inf(M) crece cuadráticamente y amplifica el error de posición
    aun usando el algoritmo exacto (Eliminación Gaussiana).
    """
    if desplazamientos_y is None:
        desplazamientos_y = [10.0, 6.0, 3.0, 1.5, 0.8, 0.4]
    rng = np.random.default_rng(semilla)
    n_true = 2.872799
    filas = []
    for ymax in desplazamientos_y:
        anclas = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, ymax], [10.0, ymax]])
        pos_real = np.array([4.0, 0.5 * ymax])
        d_reales = np.linalg.norm(anclas - pos_real, axis=1)
        rssi_limpio = rssi_log_distancia(d_reales, pt=0.0, pl0=40.0, n=n_true, d0=1.0)
        tril_ref = ensamblar_trilateracion(anclas, d_reales)

        errores_eg = []
        iters_gs = []
        for _ in range(n_rep):
            d_est = invertir_rssi_directo(rssi_limpio + rng.normal(0.0, sigma_db, size=4), n=n_true)
            tril = ensamblar_trilateracion(anclas, d_est)
            pos_eg = eliminacion_gaussiana(tril["M"], tril["C"])
            errores_eg.append(float(np.linalg.norm(pos_eg - pos_real)))
        # Medir iteraciones de Gauss-Seidel en caso nominal perturbado
        try:
            _, hist_gs = gauss_seidel(tril_ref["M"], tril_ref["C"], np.array([5.0, 0.5 * ymax]), tol=1e-5, max_iter=1000)
            k_gs = len(hist_gs)
        except RuntimeError:
            k_gs = -1

        filas.append({
            "ymax_m": ymax,
            "kappa_inf_M": tril_ref["kappa_inf"],
            "kappa_2_M": tril_ref["kappa_2"],
            "error_medio_m": float(np.mean(errores_eg)),
            "error_p95_m": float(np.percentile(errores_eg, 95)),
            "iters_gs": k_gs,
        })
    return filas


def sensibilidad_paso_edo(
    pasos_h: list[float] | None = None,
    lam: float = 2.5,
    T: float = 10.0,
) -> list[dict]:
    """Parámetro 3 (Estabilidad del algoritmo): variación del paso h en la EDO dR/dt = -lam*R + S(t).
    Con lam = 2.5 s^-1, el límite de estabilidad absoluta de Euler es h_crit = 2/lam = 0.80 s.
    Para h > 0.80 s, Euler oscila/diverge por inestabilidad algorítmica aunque el problema esté bien condicionado.
    """
    if pasos_h is None:
        pasos_h = [0.05, 0.1, 0.2, 0.4, 0.6, 0.85, 1.0]
    S0, beta = 0.85, 0.35
    f_edo = lambda t, R: -lam * R + float(entrada_analitica_S(t, S0=S0, beta=beta))

    filas = []
    for h in pasos_h:
        n_steps = int(round(T / h))
        t_grid = np.linspace(0.0, T, n_steps + 1)
        R_exact = solucion_analitica_edo_riesgo(t_grid, lam=lam, S0=S0, beta=beta, R0=0.0)
        R_eul, ev_eul = euler_edo(f_edo, t_grid, 0.0)
        R_heu, ev_heu = heun_edo(f_edo, t_grid, 0.0)
        R_rk4, ev_rk4 = rk4_edo(f_edo, t_grid, 0.0)
        filas.append({
            "h_s": h,
            "lam_h": lam * h,
            "err_max_euler": float(np.max(np.abs(R_eul - R_exact))),
            "err_max_heun": float(np.max(np.abs(R_heu - R_exact))),
            "err_max_rk4": float(np.max(np.abs(R_rk4 - R_exact))),
            "evals_euler": ev_eul,
            "evals_heun": ev_heu,
            "evals_rk4": ev_rk4,
            "euler_estable": bool(lam * h <= 2.0),
        })
    return filas
