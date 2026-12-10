"""Script interactivo para la defensa en vivo (Requisito Sección 9 del Instructivo).
Permite modificar al vuelo: tolerancia, paso de integración h, ruido sigma_RSSI y
regenerar tablas/figuras en segundos frente al tribunal.

Ejemplos de uso en vivo:
  python demo_vivo.py --tol 1e-6 --h 0.1 --sigma 1.0
  python demo_vivo.py --tol 1e-8 --h 0.9 --lam 2.5 --sigma 2.5
  python demo_vivo.py --todo
"""
from __future__ import annotations
import argparse
import numpy as np

from src.metodos_numericos.raices import biseccion, secante, newton_raphson
from src.metodos_numericos.sistemas_lineales import eliminacion_gaussiana, gauss_seidel, jacobi
from src.metodos_numericos.calculo_edo import trapecio_compuesto, simpson_13_compuesto, euler_edo, heun_edo, rk4_edo
from src.modelo.propagacion import funcion_distancia_impl, derivada_distancia_impl, rssi_log_distancia, invertir_rssi_directo
from src.modelo.trilateracion import ensamblar_trilateracion
from src.modelo.riesgo_edo import entrada_analitica_S, integral_analitica_S, solucion_analitica_edo_riesgo
from src.experimentos.ejecutar_todo import ejecutar_todos_experimentos
from src.graficas.generar_figuras import generar_todas_las_figuras


def main():
    parser = argparse.ArgumentParser(description="Demostración en vivo — Proyecto Final Métodos Numéricos (Grupo 1)")
    parser.add_argument("--tol", type=float, default=1e-6, help="Tolerancia para raíces y sistemas lineales")
    parser.add_argument("--h", type=float, default=0.1, help="Paso temporal h (s) para integración y EDO")
    parser.add_argument("--lam", type=float, default=0.5, help="Tasa de decaimiento lambda (s^-1) de la EDO de riesgo")
    parser.add_argument("--sigma", type=float, default=1.0, help="Ruido sigma_RSSI (dB) en trilateración")
    parser.add_argument("--semilla", type=int, default=42, help="Semilla aleatoria reproducible")
    parser.add_argument("--todo", action="store_true", help="Regenera todas las tablas CSV y figuras PNG del artículo")
    args = parser.parse_args()

    if args.todo:
        ejecutar_todos_experimentos()
        generar_todas_las_figuras()
        print("[OK] Todas las tablas CSV y figuras PNG del artículo fueron regeneradas en resultados/.")
        return

    print("=" * 72)
    print(f"DEMO EN VIVO — tol={args.tol:.1e} | h={args.h} s | lambda={args.lam} s^-1 | sigma_RSSI={args.sigma} dB")
    print("=" * 72)

    # 1. Raíces
    f_d = lambda d: funcion_distancia_impl(d, rssi_medido=-47.0, n=2.567841, pt=-0.150156, pl0=40.04, d0=1.0, alpha_abs=0.141585)
    df_d = lambda d: derivada_distancia_impl(d, n=2.567841, alpha_abs=0.141585)
    db, hb, eb = biseccion(f_d, 0.5, 5.0, tol=args.tol, max_iter=200)
    ds, hs, es = secante(f_d, 0.5, 4.0, tol=args.tol, max_iter=200)
    dn, hn, en = newton_raphson(f_d, df_d, 4.0, tol=args.tol, max_iter=200)
    print(f"[1. Raíces f(d)=0]  Bisección: {db:.8f} m ({len(hb)} it, {eb} ev) | "
          f"Secante: {ds:.8f} m ({len(hs)} it, {es} ev) | Newton: {dn:.8f} m ({len(hn)} it, {en} ev)")

    # 2. Trilateración 2D
    rng = np.random.default_rng(args.semilla)
    anclas = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    pos_real = np.array([4.0, 7.5])
    d_reales = np.linalg.norm(anclas - pos_real, axis=1)
    rssi_sim = rssi_log_distancia(d_reales, pt=0.0, pl0=40.0, n=2.872799) + rng.normal(0.0, args.sigma, size=4)
    d_est = invertir_rssi_directo(rssi_sim, n=2.872799)
    tril = ensamblar_trilateracion(anclas, d_est)
    p_eg = eliminacion_gaussiana(tril["M"], tril["C"])
    p_gs, h_gs = gauss_seidel(tril["M"], tril["C"], np.array([0.0, 0.0]), tol=args.tol, max_iter=2000)
    p_ja, h_ja = jacobi(tril["M"], tril["C"], np.array([0.0, 0.0]), tol=args.tol, max_iter=2000)
    err_pos = float(np.linalg.norm(p_gs - pos_real))
    print(f"[2. Trilateración]  kappa_inf(M)={tril['kappa_inf']:.2f} | Pos GS=({p_gs[0]:.4f}, {p_gs[1]:.4f}) m "
          f"({len(h_gs)} it) | Jacobi ({len(h_ja)} it) | E_pos={err_pos:.4f} m")

    # 3. Integración y EDO de riesgo
    n_steps = max(2, int(round(10.0 / args.h)))
    t_grid = np.linspace(0.0, 10.0, n_steps + 1)
    h_eff = float(t_grid[1] - t_grid[0])
    S_an = entrada_analitica_S(t_grid, S0=0.85, beta=0.35)
    E_ex = integral_analitica_S(10.0, S0=0.85, beta=0.35)
    E_tr = trapecio_compuesto(S_an, h_eff)
    E_si = simpson_13_compuesto(S_an, h_eff)
    print(f"[3. Integración E]  Exacta={E_ex:.6f} | Trapecio err={abs(E_tr-E_ex):.2e} | Simpson 1/3 err={abs(E_si-E_ex):.2e}")

    f_edo = lambda t, R: -args.lam * R + float(entrada_analitica_S(t, S0=0.85, beta=0.35))
    R_ex = solucion_analitica_edo_riesgo(t_grid, lam=args.lam, S0=0.85, beta=0.35, R0=0.0)
    R_eu, _ = euler_edo(f_edo, t_grid, 0.0)
    R_he, _ = heun_edo(f_edo, t_grid, 0.0)
    R_rk, _ = rk4_edo(f_edo, t_grid, 0.0)
    print(f"[4. EDO Riesgo R]   lam*h={args.lam*h_eff:.2f} (límite Euler=2.0) | "
          f"Máx err Euler={np.max(np.abs(R_eu-R_ex)):.3e} | Heun={np.max(np.abs(R_he-R_ex)):.3e} | RK4={np.max(np.abs(R_rk-R_ex)):.3e}")


if __name__ == "__main__":
    main()
