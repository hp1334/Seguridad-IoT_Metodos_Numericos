"""Generación automática de las 5 figuras del artículo IEEE (300 DPI, ejes rotulados y unidades)."""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.metodos_numericos.raices import biseccion, secante, newton_raphson
from src.metodos_numericos.sistemas_lineales import eliminacion_gaussiana, gauss_seidel, jacobi
from src.metodos_numericos.ajuste_interpolacion import interpolacion_lagrange, spline_cubico_natural
from src.metodos_numericos.calculo_edo import euler_edo, heun_edo, rk4_edo
from src.modelo.propagacion import (
    funcion_distancia_impl,
    derivada_distancia_impl,
    rssi_log_distancia,
    invertir_rssi_directo,
    calibrar_log_distancia_ols,
)
from src.modelo.trilateracion import ensamblar_trilateracion
from src.modelo.sensores_ciberfisicos import generar_escenario_intrusion_ciberfisica
from src.modelo.riesgo_edo import entrada_analitica_S, solucion_analitica_edo_riesgo, construir_f_edo_desde_serie
from src.experimentos.sensibilidad import (
    sensibilidad_ruido_rssi,
    sensibilidad_geometria_anclas,
    sensibilidad_paso_edo,
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})


def generar_todas_las_figuras(dir_figuras: str = "resultados/figuras") -> list[str]:
    os.makedirs(dir_figuras, exist_ok=True)
    generadas = []

    # -------------------------------------------------------------------------
    # FIGURA 1: Convergencia de Fase 1 corregida (Raíces + Gauss-Seidel vs Jacobi + Plano 2D)
    # -------------------------------------------------------------------------
    f_d = lambda d: funcion_distancia_impl(d, rssi_medido=-47.0, n=2.567841, pt=-0.150156, pl0=40.04, d0=1.0, alpha_abs=0.141585)
    df_d = lambda d: derivada_distancia_impl(d, n=2.567841, alpha_abs=0.141585)
    _, h_bis, _ = biseccion(f_d, 0.5, 5.0, tol=1e-6, max_iter=100, referencia=1.80)
    _, h_sec, _ = secante(f_d, 0.5, 4.0, tol=1e-6, max_iter=100, referencia=1.80)
    _, h_new, _ = newton_raphson(f_d, df_d, 4.0, tol=1e-6, max_iter=100, referencia=1.80)

    anclas = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    pos_real = np.array([4.0, 7.5])
    rssi_f1 = np.array([-66.2036, -68.3630, -58.7053, -61.8303])
    dists_f1 = invertir_rssi_directo(rssi_f1, n=2.872799, pt=0.0, pl0=40.0, d0=1.0)
    tril = ensamblar_trilateracion(anclas, dists_f1)
    pos_eg = eliminacion_gaussiana(tril["M"], tril["C"])
    pos_gs, h_gs = gauss_seidel(tril["M"], tril["C"], np.array([0.0, 0.0]), tol=1e-5, max_iter=1000, referencia=pos_eg)
    _, h_jac = jacobi(tril["M"], tril["C"], np.array([0.0, 0.0]), tol=1e-5, max_iter=1000, referencia=pos_eg)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))

    axes[0].semilogy([r["k"] for r in h_bis], [max(r["et"], 1e-16) for r in h_bis], "o-", lw=1.4, ms=3.5, label="Bisección (p=1)")
    axes[0].semilogy([r["k"] for r in h_sec], [max(r["et"], 1e-16) for r in h_sec], "s-", lw=1.6, ms=4.5, label="Secante (p≈1.62)")
    axes[0].semilogy([r["k"] for r in h_new], [max(r["et"], 1e-16) for r in h_new], "^-", lw=1.6, ms=4.5, label="Newton-Raphson (p=2)")
    axes[0].set_title("(a) Convergencia raíces f(d)=0")
    axes[0].set_xlabel("Iteración k")
    axes[0].set_ylabel("Error verdadero |d_k - d_ref| (m)")
    axes[0].legend(loc="upper right")

    axes[1].semilogy([r["k"] for r in h_jac], [max(r["ea"], 1e-16) for r in h_jac], "o-", lw=1.4, ms=3.5, label="Jacobi")
    axes[1].semilogy([r["k"] for r in h_gs], [max(r["ea"], 1e-16) for r in h_gs], "s-", lw=1.6, ms=4.5, label="Gauss-Seidel")
    axes[1].axhline(1e-5, color="gray", ls=":", lw=1.0, label="Tolerancia 10⁻⁵")
    axes[1].set_title("(b) Convergencia trilateración MX=C")
    axes[1].set_xlabel("Iteración k")
    axes[1].set_ylabel("Error aproximado E_a (m)")
    axes[1].legend(loc="upper right")

    axes[2].scatter(anclas[:, 0], anclas[:, 1], marker="^", s=70, color="#1f4e79", label="Anclas Wi-Fi (4)", zorder=4)
    for idx_a, (ax_c, ay_c) in enumerate(anclas):
        circ = plt.Circle((ax_c, ay_c), dists_f1[idx_a], color="#7ba0c4", fill=False, ls="--", lw=0.8, alpha=0.6)
        axes[2].add_patch(circ)
    axes[2].scatter([pos_real[0]], [pos_real[1]], marker="o", s=65, color="#1a7f37", label="Real (4.00, 7.50) m", zorder=5)
    axes[2].scatter([pos_gs[0]], [pos_gs[1]], marker="x", s=75, color="#c62828", linewidths=2.0,
                    label=f"GS ({pos_gs[0]:.2f}, {pos_gs[1]:.2f}) m", zorder=6)
    axes[2].set_xlim(-0.8, 10.8)
    axes[2].set_ylim(-0.8, 10.8)
    axes[2].set_aspect("equal", "box")
    axes[2].set_title("(c) Plano 2D recinto (10×10 m)")
    axes[2].set_xlabel("Coordenada X (m)")
    axes[2].set_ylabel("Coordenada Y (m)")
    axes[2].legend(loc="lower right", fontsize=7.5)

    plt.tight_layout()
    p1 = os.path.join(dir_figuras, "fig1_fase1_convergencia_plano.png")
    plt.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generadas.append(p1)

    # -------------------------------------------------------------------------
    # FIGURA 2: Calibración OLS log-distancia (Router + ESP32 WIDS) y Homografía Cámara USB
    # -------------------------------------------------------------------------
    rng_cal = np.random.default_rng(42)
    d_cal = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5, 9.0, 10.0])
    rssi_cal = rssi_log_distancia(d_cal, pt=0.0, pl0=40.0, n=2.85, d0=1.0) + rng_cal.normal(0.0, 0.8, size=d_cal.size)
    cal = calibrar_log_distancia_ols(d_cal, rssi_cal, d0=1.0)
    d_line = np.linspace(1.0, 10.0, 120)
    rssi_line = cal["A_est"] - 10.0 * cal["n_est"] * np.log10(d_line)

    esc = generar_escenario_intrusion_ciberfisica(t_total=10.0, h=0.1, semilla=42)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    axes[0].scatter(np.log10(d_cal), rssi_cal, color="#1f4e79", s=38, label="Lecturas RSSI (ESP32 WIDS)")
    axes[0].plot(np.log10(d_line), rssi_line, color="#c62828", lw=1.8,
                 label=f"Ajuste OLS: A={cal['A_est']:.2f} dBm, n={cal['n_est']:.2f}\nR²={cal['r2']:.4f}, RMSE={cal['rmse_db']:.2f} dB")
    axes[0].set_title("(a) Ajuste OLS modelo log-distancia RF")
    axes[0].set_xlabel(r"$\log_{10}(d / d_0)$ (adimensional)")
    axes[0].set_ylabel("Potencia recibida RSSI (dBm)")
    axes[0].legend(loc="upper right")

    axes[1].plot(esc["pts_real_2d"][:, 0], esc["pts_real_2d"][:, 1], color="#1a7f37", lw=2.0, label="Trayectoria real (piso)")
    axes[1].scatter(esc["pts_cam_m"][::3, 0], esc["pts_cam_m"][::3, 1], color="#d97706", s=22, alpha=0.85, label="Proyección homografía H (cámara)")
    # Zona protegida 1x1 m alrededor de (1.5, 0.4)
    zona_x = [1.0, 2.0, 2.0, 1.0, 1.0]
    zona_y = [0.0, 0.0, 1.0, 1.0, 0.0]
    axes[1].plot(zona_x, zona_y, color="#c62828", ls="--", lw=1.6, label="Zona protegida (1×1 m)")
    axes[1].set_title("(b) Proyección homográfica DLT/Gauss (Cámara USB)")
    axes[1].set_xlabel("Coordenada X en piso (m)")
    axes[1].set_ylabel("Coordenada Y en piso (m)")
    axes[1].set_xlim(0.2, 2.8)
    axes[1].set_ylim(-0.1, 3.1)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    p2 = os.path.join(dir_figuras, "fig2_ols_rf_y_homografia.png")
    plt.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generadas.append(p2)

    # -------------------------------------------------------------------------
    # FIGURA 3: HC-SR04 + ESP32 #1: Filtrado, Spline vs Lagrange (Runge) y Derivación O(h^2)
    # -------------------------------------------------------------------------
    t_grid = esc["t_grid"]
    idx_nod = np.linspace(0, t_grid.size - 1, 13, dtype=int)
    t_nod = t_grid[idx_nod]
    d_nod = esc["d_ultra_med"][idx_nod]
    y_lag = interpolacion_lagrange(t_nod, d_nod, t_grid)
    y_spl, _ = spline_cubico_natural(t_nod, d_nod, t_grid)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6))
    axes[0].scatter(esc["t_udp"], esc["d_ultra_crudo"], color="#9e9e9e", s=12, alpha=0.65, label="HC-SR04 crudo (picos + jitter UDP)")
    axes[0].plot(t_grid, esc["d_true"], color="black", lw=1.4, ls="--", label="Trayectoria real d(t)")
    axes[0].plot(t_grid, y_lag, color="#c62828", lw=1.2, alpha=0.85, label="Lagrange/Newton grado 12 (Runge)")
    axes[0].plot(t_grid, y_spl, color="#1f4e79", lw=1.8, label="Spline cúbico natural C²")
    axes[0].axhline(1.0, color="#d97706", ls=":", lw=1.3, label="Perímetro crítico d_c = 1.0 m")
    axes[0].set_ylim(0.0, 5.8)
    axes[0].set_title("(a) Filtrado e interpolación HC-SR04 / ESP32")
    axes[0].set_xlabel("Tiempo t (s)")
    axes[0].set_ylabel("Distancia radial d(t) (m)")
    axes[0].legend(loc="upper right", fontsize=7.4)

    axes[1].plot(t_grid, esc["v_true"], color="black", lw=1.5, ls="--", label="Velocidad real v(t)")
    axes[1].plot(t_grid, esc["v_num"], color="#1f4e79", lw=1.8, label="Diferencias finitas O(h²) sobre OLS")
    axes[1].set_title("(b) Velocidad de aproximación por derivación O(h²)")
    axes[1].set_xlabel("Tiempo t (s)")
    axes[1].set_ylabel("Velocidad radial v(t) (m/s)")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    p3 = os.path.join(dir_figuras, "fig3_interpolacion_runge_derivacion.png")
    plt.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generadas.append(p3)

    # -------------------------------------------------------------------------
    # FIGURA 4: Raspberry Pi 5 — Fusión S(t), Integración y EDO de Riesgo R(t)
    # -------------------------------------------------------------------------
    lam = 0.5
    f_edo_real = construir_f_edo_desde_serie(t_grid, esc["S_t"], lam=lam)
    R_eul_r, _ = euler_edo(f_edo_real, t_grid, 0.0)
    R_heu_r, _ = heun_edo(f_edo_real, t_grid, 0.0)
    R_rk4_r, _ = rk4_edo(f_edo_real, t_grid, 0.0)

    f_edo_an = lambda tv, Rv: -lam * Rv + float(entrada_analitica_S(tv, S0=0.85, beta=0.35))
    R_exact = solucion_analitica_edo_riesgo(t_grid, lam=lam, S0=0.85, beta=0.35, R0=0.0)
    R_eul_a, _ = euler_edo(f_edo_an, t_grid, 0.0)
    R_heu_a, _ = heun_edo(f_edo_an, t_grid, 0.0)
    R_rk4_a, _ = rk4_edo(f_edo_an, t_grid, 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6))
    axes[0].plot(t_grid, esc["S_t"], color="#6b7280", lw=1.2, ls="--", label="Amenaza fusionada S(t)")
    axes[0].fill_between(t_grid, 0, esc["S_t"], color="#cbd5e1", alpha=0.35, label="Exposición E = ∫S(t)dt")
    axes[0].plot(t_grid, R_rk4_r, color="#1f4e79", lw=2.0, label="Riesgo R(t) — RK4 (h=0.1 s)")
    axes[0].axhline(0.6, color="#f59e0b", ls=":", lw=1.2, label="Umbrales alarma (0.6 / 1.0 / 1.4)")
    axes[0].axhline(1.0, color="#ea580c", ls=":", lw=1.2)
    axes[0].axhline(1.4, color="#c62828", ls=":", lw=1.2)
    axes[0].set_title("(a) Fusión multisensor y EDO de riesgo (RPi 5)")
    axes[0].set_xlabel("Tiempo t (s)")
    axes[0].set_ylabel("Puntuación S(t) / Índice R(t) (u. adim.)")
    axes[0].legend(loc="upper left", fontsize=7.4)

    axes[1].semilogy(t_grid[1:], np.maximum(np.abs(R_eul_a[1:] - R_exact[1:]), 1e-15), lw=1.6, color="#c62828", label="Euler O(h)")
    axes[1].semilogy(t_grid[1:], np.maximum(np.abs(R_heu_a[1:] - R_exact[1:]), 1e-15), lw=1.6, color="#d97706", label="Heun / RK2 O(h²)")
    axes[1].semilogy(t_grid[1:], np.maximum(np.abs(R_rk4_a[1:] - R_exact[1:]), 1e-15), lw=1.8, color="#1f4e79", label="Runge-Kutta 4 O(h⁴)")
    axes[1].set_title("(b) Error absoluto frente a solución analítica")
    axes[1].set_xlabel("Tiempo t (s)")
    axes[1].set_ylabel("|R_num(t) - R_exact(t)| (escala log)")
    axes[1].legend(loc="center right")

    plt.tight_layout()
    p4 = os.path.join(dir_figuras, "fig4_fusion_edo_riesgo.png")
    plt.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generadas.append(p4)

    # -------------------------------------------------------------------------
    # FIGURA 5: Análisis de sensibilidad (Condicionamiento del problema vs Estabilidad del algoritmo)
    # -------------------------------------------------------------------------
    s_rssi = sensibilidad_ruido_rssi()
    s_geom = sensibilidad_geometria_anclas()
    s_edo = sensibilidad_paso_edo()

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.45))

    sigmas = [r["sigma_db"] for r in s_rssi]
    err_med = [r["error_medio_m"] for r in s_rssi]
    err_p95 = [r["error_p95_m"] for r in s_rssi]
    axes[0].plot(sigmas, err_med, "o-", color="#1f4e79", lw=1.7, label="Error medio (m)")
    axes[0].plot(sigmas, err_p95, "s--", color="#c62828", lw=1.4, label="Percentil 95 (m)")
    axes[0].set_title("(a) Sensibilidad a σ_RSSI (Problema)")
    axes[0].set_xlabel("Desviación ruido σ_RSSI (dB)")
    axes[0].set_ylabel("Error de posición E_pos (m)")
    axes[0].legend(loc="upper left")

    kappas = [r["kappa_inf_M"] for r in s_geom]
    err_g = [r["error_medio_m"] for r in s_geom]
    axes[1].loglog(kappas, err_g, "D-", color="#7c2d12", lw=1.7, ms=5, label="Error medio (Gauss exacto)")
    axes[1].set_title("(b) Condicionamiento κ_∞(M) (Geometría)")
    axes[1].set_xlabel("Número de condición κ_∞(M)")
    axes[1].set_ylabel("Error de posición E_pos (m)")
    axes[1].legend(loc="upper left")

    hs = [r["h_s"] for r in s_edo]
    e_eul = [r["err_max_euler"] for r in s_edo]
    e_heu = [r["err_max_heun"] for r in s_edo]
    e_rk4 = [r["err_max_rk4"] for r in s_edo]
    axes[2].semilogy(hs, e_eul, "o-", color="#c62828", lw=1.6, label="Euler (inestable h>0.8 s)")
    axes[2].semilogy(hs, e_heu, "s-", color="#d97706", lw=1.6, label="Heun / RK2")
    axes[2].semilogy(hs, e_rk4, "^-", color="#1f4e79", lw=1.8, label="RK4")
    axes[2].axvline(0.8, color="black", ls=":", lw=1.2, label="h_crit Euler = 2/λ = 0.8 s")
    axes[2].set_title("(c) Estabilidad algorítmica vs paso h")
    axes[2].set_xlabel("Paso de integración h (s)")
    axes[2].set_ylabel("Error máximo |R - R_exact|")
    axes[2].legend(loc="lower right", fontsize=7.2)

    plt.tight_layout()
    p5 = os.path.join(dir_figuras, "fig5_analisis_sensibilidad.png")
    plt.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generadas.append(p5)

    return generadas


if __name__ == "__main__":
    figs = generar_todas_las_figuras()
    print("Figuras generadas:", figs)
