"""Script maestro reproducible: ejecuta todos los experimentos, mide tiempos de cómputo reales,
exporta todas las tablas CSV y prepara los datos para generar las figuras del artículo IEEE.
"""
from __future__ import annotations
import csv
import json
import math
import os
import time
import numpy as np

from src.metodos_numericos.errores import epsilon_maquina, error_verdadero
from src.metodos_numericos.raices import biseccion, secante, newton_raphson
from src.metodos_numericos.sistemas_lineales import eliminacion_gaussiana, gauss_seidel, jacobi
from src.metodos_numericos.ajuste_interpolacion import (
    interpolacion_lagrange,
    interpolacion_newton,
    spline_cubico_natural,
    evaluar_ols,
)
from src.metodos_numericos.calculo_edo import (
    trapecio_compuesto,
    simpson_13_compuesto,
    euler_edo,
    heun_edo,
    rk4_edo,
)
from src.modelo.propagacion import (
    rssi_log_distancia,
    funcion_calibracion_n,
    derivada_calibracion_n,
    funcion_distancia_impl,
    derivada_distancia_impl,
    invertir_rssi_directo,
    calibrar_log_distancia_ols,
)
from src.modelo.trilateracion import ensamblar_trilateracion
from src.modelo.sensores_ciberfisicos import generar_escenario_intrusion_ciberfisica
from src.modelo.riesgo_edo import (
    entrada_analitica_S,
    integral_analitica_S,
    solucion_analitica_edo_riesgo,
    construir_f_edo_desde_serie,
)
from src.experimentos.sensibilidad import (
    sensibilidad_ruido_rssi,
    sensibilidad_geometria_anclas,
    sensibilidad_paso_edo,
)
from src.experimentos.validacion_externa import ejecutar_validacion_externa


def medir_tiempo_ms(fn, repeticiones: int = 200) -> float:
    """Mide el tiempo promedio por ejecución en milisegundos usando time.perf_counter."""
    t0 = time.perf_counter()
    for _ in range(repeticiones):
        fn()
    t1 = time.perf_counter()
    return ((t1 - t0) / repeticiones) * 1000.0


def guardar_csv(ruta: str, filas: list[dict]) -> None:
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    if not filas:
        return
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        writer.writeheader()
        writer.writerows(filas)


def ejecutar_todos_experimentos(dir_salida: str = "resultados") -> dict:
    tab_dir = os.path.join(dir_salida, "tablas")
    os.makedirs(tab_dir, exist_ok=True)

    # =========================================================================
    # BLOQUE A: REPRODUCCIÓN EXACTA FASE 1 + TABLAS DE ITERACIONES (OBSERVACIÓN FASE 1)
    # =========================================================================
    eps_m = epsilon_maquina()
    # A.1 Raíz no lineal de distancia (modelo con absorción lineal para contraste real de convergencia)
    f_d = lambda d: funcion_distancia_impl(d, rssi_medido=-47.0, n=2.567841, pt=-0.150156, pl0=40.04, d0=1.0, alpha_abs=0.141585)
    df_d = lambda d: derivada_distancia_impl(d, n=2.567841, alpha_abs=0.141585)
    d_ref_exact = 1.800000

    d_bis, hist_bis, ev_bis = biseccion(f_d, 0.5, 5.0, tol=1e-6, max_iter=100, referencia=d_ref_exact)
    d_sec, hist_sec, ev_sec = secante(f_d, 0.5, 4.0, tol=1e-6, max_iter=100, referencia=d_ref_exact)
    d_new, hist_new, ev_new = newton_raphson(f_d, df_d, 4.0, tol=1e-6, max_iter=100, referencia=d_ref_exact)

    t_bis_ms = medir_tiempo_ms(lambda: biseccion(f_d, 0.5, 5.0, tol=1e-6, max_iter=100), 500)
    t_sec_ms = medir_tiempo_ms(lambda: secante(f_d, 0.5, 4.0, tol=1e-6, max_iter=100), 500)
    t_new_ms = medir_tiempo_ms(lambda: newton_raphson(f_d, df_d, 4.0, tol=1e-6, max_iter=100), 500)

    guardar_csv(os.path.join(tab_dir, "iteraciones_secante.csv"), hist_sec)
    guardar_csv(os.path.join(tab_dir, "iteraciones_newton.csv"), hist_new)
    guardar_csv(os.path.join(tab_dir, "iteraciones_biseccion.csv"), hist_bis)

    # A.2 Calibración Fase 1 (semilla 42, anclas en [0,10]^2, objetivo (4.0, 7.5))
    f_n_f1 = lambda nv: funcion_calibracion_n(nv, rssi_ref=-60.08, d_ref=5.0, pt=0.0, pl0=40.0, d0=1.0)
    n_f1, hist_n_f1, _ = secante(f_n_f1, 2.0, 4.0, tol=1e-4, max_iter=50)

    anclas_f1 = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    pos_ref_f1 = np.array([4.0, 7.5])
    rssi_f1 = np.array([-66.2036, -68.3630, -58.7053, -61.8303])
    dists_f1 = invertir_rssi_directo(rssi_f1, n=n_f1, pt=0.0, pl0=40.0, d0=1.0)
    tril_f1 = ensamblar_trilateracion(anclas_f1, dists_f1)

    x0_lin = np.array([0.0, 0.0])
    pos_eg = eliminacion_gaussiana(tril_f1["M"], tril_f1["C"])
    pos_gs, hist_gs = gauss_seidel(tril_f1["M"], tril_f1["C"], x0_lin, tol=1e-5, max_iter=1000, referencia=pos_eg)
    pos_jac, hist_jac = jacobi(tril_f1["M"], tril_f1["C"], x0_lin, tol=1e-5, max_iter=1000, referencia=pos_eg)

    t_eg_ms = medir_tiempo_ms(lambda: eliminacion_gaussiana(tril_f1["M"], tril_f1["C"]), 500)
    t_gs_ms = medir_tiempo_ms(lambda: gauss_seidel(tril_f1["M"], tril_f1["C"], x0_lin, tol=1e-5, max_iter=1000), 500)
    t_jac_ms = medir_tiempo_ms(lambda: jacobi(tril_f1["M"], tril_f1["C"], x0_lin, tol=1e-5, max_iter=1000), 500)

    # Exportar tabla de iteraciones de Gauss-Seidel (solicitada explícitamente en Fase 1)
    filas_gs_csv = []
    for row in hist_gs:
        filas_gs_csv.append({
            "k": row["k"],
            "x_m": round(row["x"][0], 6),
            "y_m": round(row["x"][1], 6),
            "ea_m": row["ea"],
            "er_pct": row["er_pct"],
            "residuo": row["residuo"],
        })
    guardar_csv(os.path.join(tab_dir, "iteraciones_gauss_seidel.csv"), filas_gs_csv)

    e_pos_f1, e_pos_pct_f1 = error_verdadero(pos_gs, pos_ref_f1)

    # =========================================================================
    # BLOQUE B: CALIBRACIÓN MULTIPUNTO RF POR MÍNIMOS CUADRADOS (UNIDAD 4 — ROUTER + ESP32 WIDS)
    # =========================================================================
    rng_cal = np.random.default_rng(42)
    d_cal = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5, 9.0, 10.0])
    # Parámetros reales del recinto (A = -40.0 dBm, n = 2.85) con ruido realista de 0.8 dB
    rssi_cal = rssi_log_distancia(d_cal, pt=0.0, pl0=40.0, n=2.85, d0=1.0) + rng_cal.normal(0.0, 0.8, size=d_cal.size)
    cal_ols = calibrar_log_distancia_ols(d_cal, rssi_cal, d0=1.0)
    t_ols_ms = medir_tiempo_ms(lambda: calibrar_log_distancia_ols(d_cal, rssi_cal, d0=1.0), 300)

    guardar_csv(os.path.join(tab_dir, "calibracion_rssi_ols.csv"), [
        {"d_m": float(di), "log10_d": float(ui), "rssi_medido_dbm": float(ri), "rssi_ajustado_dbm": float(rhi)}
        for di, ui, ri, rhi in zip(d_cal, cal_ols["u"], rssi_cal, cal_ols["rssi_hat"])
    ])

    # =========================================================================
    # BLOQUE C: ESCENARIO MULTISENSOR CIBERFÍSICO DE 6 COMPONENTES (10 s @ 10 Hz)
    # =========================================================================
    esc = generar_escenario_intrusion_ciberfisica(t_total=10.0, h=0.1, semilla=42)
    t_grid = esc["t_grid"]
    h = esc["h"]

    # C.1 Comparación de Interpolación: Lagrange vs. Newton vs. Spline cúbico natural
    # Muestreamos 13 nodos (cada ~0.83 s) sobre la señal ultrasónica con un cambio brusco para evaluar Runge
    idx_nodos = np.linspace(0, t_grid.size - 1, 13, dtype=int)
    t_nod = t_grid[idx_nodos]
    d_nod = esc["d_ultra_med"][idx_nodos]

    y_lag = interpolacion_lagrange(t_nod, d_nod, t_grid)
    y_new_i = interpolacion_newton(t_nod, d_nod, t_grid)
    y_spl, _ = spline_cubico_natural(t_nod, d_nod, t_grid)

    rmse_lag = float(np.sqrt(np.mean((y_lag - esc["d_true"]) ** 2)))
    rmse_new_i = float(np.sqrt(np.mean((y_new_i - esc["d_true"]) ** 2)))
    rmse_spl = float(np.sqrt(np.mean((y_spl - esc["d_true"]) ** 2)))
    max_err_lag = float(np.max(np.abs(y_lag - esc["d_true"])))
    max_err_spl = float(np.max(np.abs(y_spl - esc["d_true"])))
    diff_lag_new = float(np.max(np.abs(y_lag - y_new_i)))

    t_lag_ms = medir_tiempo_ms(lambda: interpolacion_lagrange(t_nod, d_nod, t_grid), 200)
    t_new_i_ms = medir_tiempo_ms(lambda: interpolacion_newton(t_nod, d_nod, t_grid), 200)
    t_spl_ms = medir_tiempo_ms(lambda: spline_cubico_natural(t_nod, d_nod, t_grid), 200)

    # C.2 Predicción del instante crítico t* cuando d_ols(t) = d_c = 1.0 m (Newton vs Secante vs Bisección)
    d_crit = 1.0
    c0, c1, c2 = esc["ols_traj"]["coef_centrados"]
    tc = esc["ols_traj"]["x_centro"]
    g_t = lambda tv: (c0 + c1 * (tv - tc) + c2 * (tv - tc) ** 2) - d_crit
    dg_t = lambda tv: c1 + 2.0 * c2 * (tv - tc)
    # Solución analítica exacta de la cuadrática real d_true(t) = 4.20 - 0.52 t + 0.0165 t^2 = 1.0
    t_star_real = float((0.52 - math.sqrt(0.52 ** 2 - 4 * 0.0165 * (4.20 - d_crit))) / (2 * 0.0165))
    t_star_new, hist_tnew, ev_tnew = newton_raphson(g_t, dg_t, 5.0, tol=1e-6, max_iter=50, referencia=t_star_real)
    t_star_sec, hist_tsec, ev_tsec = secante(g_t, 4.0, 9.0, tol=1e-6, max_iter=50, referencia=t_star_real)
    t_star_bis, hist_tbis, ev_tbis = biseccion(g_t, 0.0, 10.0, tol=1e-6, max_iter=100, referencia=t_star_real)

    # C.3 Error de homografía de la cámara USB
    err_cam_vec = np.linalg.norm(esc["pts_cam_m"] - esc["pts_real_2d"], axis=1)
    err_cam_medio = float(np.mean(err_cam_vec))
    err_cam_max = float(np.max(err_cam_vec))

    # C.4 Integración numérica de exposición acumulada E = int_0^10 S(t) dt (sobre perfil analítico y sobre S(t) real)
    S_an = entrada_analitica_S(t_grid, S0=0.85, beta=0.35)
    E_exact = integral_analitica_S(10.0, S0=0.85, beta=0.35)
    E_trap_an = trapecio_compuesto(S_an, h)
    E_simp_an = simpson_13_compuesto(S_an, h)
    E_trap_real = trapecio_compuesto(esc["S_t"], h)
    E_simp_real = simpson_13_compuesto(esc["S_t"], h)

    t_trap_ms = medir_tiempo_ms(lambda: trapecio_compuesto(S_an, h), 500)
    t_simp_ms = medir_tiempo_ms(lambda: simpson_13_compuesto(S_an, h), 500)

    # C.5 Solución de la EDO de riesgo dR/dt = -0.5 R + S(t) (Euler vs Heun vs RK4)
    lam = 0.5
    f_edo_an = lambda tv, Rv: -lam * Rv + float(entrada_analitica_S(tv, S0=0.85, beta=0.35))
    R_exact = solucion_analitica_edo_riesgo(t_grid, lam=lam, S0=0.85, beta=0.35, R0=0.0)
    R_eul_an, ev_eul = euler_edo(f_edo_an, t_grid, 0.0)
    R_heu_an, ev_heu = heun_edo(f_edo_an, t_grid, 0.0)
    R_rk4_an, ev_rk4 = rk4_edo(f_edo_an, t_grid, 0.0)

    t_eul_ms = medir_tiempo_ms(lambda: euler_edo(f_edo_an, t_grid, 0.0), 300)
    t_heu_ms = medir_tiempo_ms(lambda: heun_edo(f_edo_an, t_grid, 0.0), 300)
    t_rk4_ms = medir_tiempo_ms(lambda: rk4_edo(f_edo_an, t_grid, 0.0), 300)

    # También sobre la señal real fusionada S(t) de los 6 componentes
    f_edo_real = construir_f_edo_desde_serie(t_grid, esc["S_t"], lam=lam)
    R_eul_real, _ = euler_edo(f_edo_real, t_grid, 0.0)
    R_heu_real, _ = heun_edo(f_edo_real, t_grid, 0.0)
    R_rk4_real, _ = rk4_edo(f_edo_real, t_grid, 0.0)

    # Guardar serie temporal completa del ensayo ciberfísico en CSV
    guardar_csv(os.path.join(tab_dir, "serie_ciberfisica_10hz.csv"), [
        {
            "t_s": float(t_grid[i]),
            "d_true_m": float(esc["d_true"][i]),
            "d_ultra_crudo_m": float(esc["d_ultra_crudo"][i]),
            "d_ultra_sync_m": float(esc["d_ultra_sync"][i]),
            "d_ols_m": float(esc["d_ols"][i]),
            "v_num_ms": float(esc["v_num"][i]),
            "d_cam_m": float(esc["d_cam"][i]),
            "rssi_ema_dbm": float(esc["rssi_ema"][i]),
            "S_t": float(esc["S_t"][i]),
            "R_rk4": float(R_rk4_real[i]),
        }
        for i in range(t_grid.size)
    ])

    # =========================================================================
    # BLOQUE D: TABLA MAESTRA COMPARATIVA DE MÉTODOS (REQUISITO 2 — 3 DIMENSIONES)
    # =========================================================================
    tabla_comparativa = [
        # Raíces (Unidad 2)
        {"tarea": "Raíz distancia f(d)=0", "metodo": "Bisección (O(1))", "precision_error": abs(d_bis - d_ref_exact),
         "unidad_err": "m", "iters_o_evals": f"{len(hist_bis)} it. ({ev_bis} ev.)", "tiempo_ms": round(t_bis_ms, 4)},
        {"tarea": "Raíz distancia f(d)=0", "metodo": "Secante (p≈1.618)", "precision_error": abs(d_sec - d_ref_exact),
         "unidad_err": "m", "iters_o_evals": f"{len(hist_sec)} it. ({ev_sec} ev.)", "tiempo_ms": round(t_sec_ms, 4)},
        {"tarea": "Raíz distancia f(d)=0", "metodo": "Newton-Raphson (p=2)", "precision_error": abs(d_new - d_ref_exact),
         "unidad_err": "m", "iters_o_evals": f"{len(hist_new)} it. ({ev_new} ev.)", "tiempo_ms": round(t_new_ms, 4)},
        # Sistemas lineales (Unidad 3)
        {"tarea": "Trilateración MX=C", "metodo": "Jacobi", "precision_error": float(np.linalg.norm(pos_jac - pos_eg)),
         "unidad_err": "m", "iters_o_evals": f"{len(hist_jac)} it.", "tiempo_ms": round(t_jac_ms, 4)},
        {"tarea": "Trilateración MX=C", "metodo": "Gauss-Seidel", "precision_error": float(np.linalg.norm(pos_gs - pos_eg)),
         "unidad_err": "m", "iters_o_evals": f"{len(hist_gs)} it.", "tiempo_ms": round(t_gs_ms, 4)},
        {"tarea": "Trilateración MX=C", "metodo": "Elim. Gaussiana (piv.)", "precision_error": 0.0,
         "unidad_err": "m", "iters_o_evals": "Directo (1 paso)", "tiempo_ms": round(t_eg_ms, 4)},
        # Interpolación (Unidad 4 — 2.º hemiciclo)
        {"tarea": "Interpolación trayectoria", "metodo": "Lagrange (grado 12)", "precision_error": rmse_lag,
         "unidad_err": "m (RMSE)", "iters_o_evals": "13 nodos / 101 pts", "tiempo_ms": round(t_lag_ms, 4)},
        {"tarea": "Interpolación trayectoria", "metodo": "Newton (grado 12)", "precision_error": rmse_new_i,
         "unidad_err": "m (RMSE)", "iters_o_evals": "13 nodos / 101 pts", "tiempo_ms": round(t_new_i_ms, 4)},
        {"tarea": "Interpolación trayectoria", "metodo": "Spline cúbico natural", "precision_error": rmse_spl,
         "unidad_err": "m (RMSE)", "iters_o_evals": "12 tramos C^2", "tiempo_ms": round(t_spl_ms, 4)},
        # Integración (Unidad 5 — 2.º hemiciclo)
        {"tarea": "Integración exposición E", "metodo": "Trapecio compuesto O(h^2)", "precision_error": abs(E_trap_an - E_exact),
         "unidad_err": "u·s", "iters_o_evals": "101 ev. (N=100)", "tiempo_ms": round(t_trap_ms, 4)},
        {"tarea": "Integración exposición E", "metodo": "Simpson 1/3 compuesto O(h^4)", "precision_error": abs(E_simp_an - E_exact),
         "unidad_err": "u·s", "iters_o_evals": "101 ev. (N=100)", "tiempo_ms": round(t_simp_ms, 4)},
        # EDO del índice de riesgo (Unidad 6 — 2.º hemiciclo)
        {"tarea": "EDO riesgo R(t) (h=0.1 s)", "metodo": "Euler explícito O(h)", "precision_error": float(np.max(np.abs(R_eul_an - R_exact))),
         "unidad_err": "máx |e|", "iters_o_evals": f"{ev_eul} ev.", "tiempo_ms": round(t_eul_ms, 4)},
        {"tarea": "EDO riesgo R(t) (h=0.1 s)", "metodo": "Heun / RK2 O(h^2)", "precision_error": float(np.max(np.abs(R_heu_an - R_exact))),
         "unidad_err": "máx |e|", "iters_o_evals": f"{ev_heu} ev.", "tiempo_ms": round(t_heu_ms, 4)},
        {"tarea": "EDO riesgo R(t) (h=0.1 s)", "metodo": "Runge-Kutta 4 O(h^4)", "precision_error": float(np.max(np.abs(R_rk4_an - R_exact))),
         "unidad_err": "máx |e|", "iters_o_evals": f"{ev_rk4} ev.", "tiempo_ms": round(t_rk4_ms, 4)},
    ]
    guardar_csv(os.path.join(tab_dir, "comparacion_metodos.csv"), tabla_comparativa)

    # =========================================================================
    # BLOQUE E: SENSIBILIDAD (REQUISITO 3) Y VALIDACIÓN EXTERNA (REQUISITO 4)
    # =========================================================================
    sens_rssi = sensibilidad_ruido_rssi()
    sens_geom = sensibilidad_geometria_anclas()
    sens_edo = sensibilidad_paso_edo()
    val_ext = ejecutar_validacion_externa()

    guardar_csv(os.path.join(tab_dir, "sensibilidad_rssi.csv"), sens_rssi)
    guardar_csv(os.path.join(tab_dir, "sensibilidad_geometria.csv"), sens_geom)
    guardar_csv(os.path.join(tab_dir, "sensibilidad_paso_edo.csv"), sens_edo)
    guardar_csv(os.path.join(tab_dir, "validacion_externa.csv"), val_ext)

    # Resumen JSON completo
    resumen = {
        "epsilon_maquina": eps_m,
        "fase1_reproducida": {
            "n_secante": n_f1,
            "iters_n_secante": len(hist_n_f1),
            "kappa_inf_M": tril_f1["kappa_inf"],
            "pos_gs": pos_gs.tolist(),
            "pos_eg": pos_eg.tolist(),
            "pos_jac": pos_jac.tolist(),
            "iters_gs": len(hist_gs),
            "iters_jac": len(hist_jac),
            "error_pos_m": e_pos_f1,
            "error_pos_pct": e_pos_pct_f1,
        },
        "raices_distancia": {
            "biseccion_iters": len(hist_bis), "biseccion_evals": ev_bis, "biseccion_val": d_bis, "biseccion_ms": t_bis_ms,
            "secante_iters": len(hist_sec), "secante_evals": ev_sec, "secante_val": d_sec, "secante_ms": t_sec_ms,
            "newton_iters": len(hist_new), "newton_evals": ev_new, "newton_val": d_new, "newton_ms": t_new_ms,
        },
        "ols_rf": {
            "A_est_dbm": cal_ols["A_est"],
            "n_est": cal_ols["n_est"],
            "r2": cal_ols["r2"],
            "rmse_db": cal_ols["rmse_db"],
            "kappa_centrado": cal_ols["kappa_centrado"],
            "kappa_sin_centrar": cal_ols["kappa_sin_centrar"],
            "tiempo_ms": t_ols_ms,
        },
        "ciberfisico_6_componentes": {
            "ols_traj_r2": esc["ols_traj"]["r2"],
            "ols_traj_rmse_m": esc["ols_traj"]["rmse"],
            "ols_traj_kappa_centrado": esc["ols_traj"]["kappa_centrado"],
            "ols_traj_kappa_sin_centrar": esc["ols_traj"]["kappa_sin_centrar"],
            "rmse_lagrange_m": rmse_lag,
            "max_err_lagrange_m": max_err_lag,
            "rmse_spline_m": rmse_spl,
            "max_err_spline_m": max_err_spl,
            "diff_lagrange_newton_m": diff_lag_new,
            "t_star_real_s": t_star_real,
            "t_star_newton_s": t_star_new,
            "t_star_newton_iters": len(hist_tnew),
            "t_star_secante_iters": len(hist_tsec),
            "t_star_biseccion_iters": len(hist_tbis),
            "homografia_kappa": esc["homografia"]["kappa_dlt"],
            "cam_err_medio_m": err_cam_medio,
            "cam_err_max_m": err_cam_max,
            "E_exact": E_exact,
            "E_trap_an": E_trap_an,
            "E_simp_an": E_simp_an,
            "E_trap_real": E_trap_real,
            "E_simp_real": E_simp_real,
            "R_final_exact": float(R_exact[-1]),
            "R_final_rk4_real": float(R_rk4_real[-1]),
            "R_err_max_euler": float(np.max(np.abs(R_eul_an - R_exact))),
            "R_err_max_heun": float(np.max(np.abs(R_heu_an - R_exact))),
            "R_err_max_rk4": float(np.max(np.abs(R_rk4_an - R_exact))),
            "v_rmse_ms": float(np.sqrt(np.mean((esc["v_num"] - esc["v_true"]) ** 2))),
        },
        "comparacion_metodos": tabla_comparativa,
        "sensibilidad_rssi": sens_rssi,
        "sensibilidad_geometria": sens_geom,
        "sensibilidad_paso_edo": sens_edo,
        "validacion_externa": val_ext,
    }

    with open(os.path.join(dir_salida, "resumen_resultados.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    return resumen


if __name__ == "__main__":
    res = ejecutar_todos_experimentos()
    print("=== EJECUCIÓN COMPLETA FINALIZADA ===")
    print(f"Épsilon máquina: {res['epsilon_maquina']:.3e}")
    print("Fase 1 reproducida:", res["fase1_reproducida"])
    print("OLS RF:", res["ols_rf"])
    print("Ciberfísico 6 componentes:", json.dumps(res["ciberfisico_6_componentes"], indent=2))
