"""Validación externa independiente (Requisito 4).
SciPy se emplea exclusivamente como referencia externa de verificación, nunca en reemplazo
de las implementaciones propias ubicadas en src/metodos_numericos/.
"""
from __future__ import annotations
import numpy as np
from scipy import optimize, linalg, interpolate, integrate

from src.metodos_numericos.raices import biseccion, secante, newton_raphson
from src.metodos_numericos.sistemas_lineales import eliminacion_gaussiana, gauss_seidel
from src.metodos_numericos.ajuste_interpolacion import spline_cubico_natural
from src.metodos_numericos.calculo_edo import trapecio_compuesto, simpson_13_compuesto, euler_edo, heun_edo, rk4_edo
from src.modelo.propagacion import funcion_distancia_impl, derivada_distancia_impl
from src.modelo.riesgo_edo import entrada_analitica_S, integral_analitica_S, solucion_analitica_edo_riesgo


def ejecutar_validacion_externa() -> list[dict]:
    """Contrasta cada bloque numérico propio contra referencias independientes (analíticas y SciPy)."""
    resultados = []

    # 1) Raíz no lineal de distancia con absorción lineal (f(d) = 0) vs scipy.optimize.brentq
    f_d = lambda d: funcion_distancia_impl(d, rssi_medido=-47.0, n=2.567841, pt=-0.150156, pl0=40.04, d0=1.0, alpha_abs=0.141585)
    df_d = lambda d: derivada_distancia_impl(d, n=2.567841, alpha_abs=0.141585)
    d_sec, _, _ = secante(f_d, 0.5, 4.0, tol=1e-10, max_iter=100)
    d_new, _, _ = newton_raphson(f_d, df_d, 2.5, tol=1e-10, max_iter=100)
    d_scipy = float(optimize.brentq(f_d, 0.1, 10.0, xtol=1e-13))
    resultados.append({
        "tarea": "Raíz distancia implícita (Secante propio)",
        "referencia_externa": "scipy.optimize.brentq",
        "valor_propio": d_sec,
        "valor_referencia": d_scipy,
        "diff_abs": abs(d_sec - d_scipy),
        "diff_rel_pct": abs(d_sec - d_scipy) / abs(d_scipy) * 100.0,
        "unidad": "m",
    })
    resultados.append({
        "tarea": "Raíz distancia implícita (Newton-Raphson propio)",
        "referencia_externa": "scipy.optimize.brentq",
        "valor_propio": d_new,
        "valor_referencia": d_scipy,
        "diff_abs": abs(d_new - d_scipy),
        "diff_rel_pct": abs(d_new - d_scipy) / abs(d_scipy) * 100.0,
        "unidad": "m",
    })

    # 2) Sistema lineal de trilateración (Escenario Fase 1 semilla 42) vs scipy.linalg.solve
    M = np.array([[600.0, 200.0], [200.0, 600.0]])
    # Verificar contra escenario real de Fase 1
    anclas = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    dists = np.array([8.1682, 9.7117, 4.4784, 5.7530])
    from src.modelo.trilateracion import ensamblar_trilateracion
    tril = ensamblar_trilateracion(anclas, dists)
    x_gs, _ = gauss_seidel(tril["M"], tril["C"], np.array([5.0, 5.0]), tol=1e-10, max_iter=1000)
    x_eg = eliminacion_gaussiana(tril["M"], tril["C"])
    x_scipy = linalg.solve(tril["M"], tril["C"])
    diff_gs = float(np.linalg.norm(x_gs - x_scipy))
    diff_eg = float(np.linalg.norm(x_eg - x_scipy))
    resultados.append({
        "tarea": "Trilateración 2D (Gauss-Seidel propio)",
        "referencia_externa": "scipy.linalg.solve",
        "valor_propio": float(np.linalg.norm(x_gs)),
        "valor_referencia": float(np.linalg.norm(x_scipy)),
        "diff_abs": diff_gs,
        "diff_rel_pct": diff_gs / float(np.linalg.norm(x_scipy)) * 100.0,
        "unidad": "m",
    })
    resultados.append({
        "tarea": "Trilateración 2D (Eliminación Gaussiana propia)",
        "referencia_externa": "scipy.linalg.solve",
        "valor_propio": float(np.linalg.norm(x_eg)),
        "valor_referencia": float(np.linalg.norm(x_scipy)),
        "diff_abs": diff_eg,
        "diff_rel_pct": diff_eg / float(np.linalg.norm(x_scipy)) * 100.0,
        "unidad": "m",
    })

    # 3) Spline cúbico natural propio vs scipy.interpolate.CubicSpline(bc_type='natural')
    xn = np.linspace(0.0, 10.0, 11)
    yn = 4.2 - 0.52 * xn + 0.0165 * xn ** 2 + 0.08 * np.sin(xn)
    xe = np.linspace(0.0, 10.0, 101)
    y_sp_prop, _ = spline_cubico_natural(xn, yn, xe)
    y_sp_scipy = interpolate.CubicSpline(xn, yn, bc_type="natural")(xe)
    err_sp = float(np.max(np.abs(y_sp_prop - y_sp_scipy)))
    resultados.append({
        "tarea": "Spline cúbico natural (error máximo en 101 pts)",
        "referencia_externa": "scipy.interpolate.CubicSpline",
        "valor_propio": float(y_sp_prop[50]),
        "valor_referencia": float(y_sp_scipy[50]),
        "diff_abs": err_sp,
        "diff_rel_pct": err_sp / float(np.max(np.abs(y_sp_scipy))) * 100.0,
        "unidad": "m",
    })

    # 4) Integración numérica de exposición acumulada vs solución analítica exacta y scipy.integrate.simpson
    h = 0.1
    t_int = np.arange(0.0, 10.0 + 1e-9, h)
    S_analit = entrada_analitica_S(t_int, S0=0.85, beta=0.35)
    E_exact = integral_analitica_S(10.0, S0=0.85, beta=0.35)
    E_trap = trapecio_compuesto(S_analit, h)
    E_simp = simpson_13_compuesto(S_analit, h)
    E_scipy = float(integrate.simpson(S_analit, dx=h))
    resultados.append({
        "tarea": "Integración exposición E (Trapecio compuesto)",
        "referencia_externa": "Solución analítica exacta",
        "valor_propio": E_trap,
        "valor_referencia": E_exact,
        "diff_abs": abs(E_trap - E_exact),
        "diff_rel_pct": abs(E_trap - E_exact) / E_exact * 100.0,
        "unidad": "u·s",
    })
    resultados.append({
        "tarea": "Integración exposición E (Simpson 1/3 compuesto)",
        "referencia_externa": "Solución analítica exacta",
        "valor_propio": E_simp,
        "valor_referencia": E_exact,
        "diff_abs": abs(E_simp - E_exact),
        "diff_rel_pct": abs(E_simp - E_exact) / E_exact * 100.0,
        "unidad": "u·s",
    })
    resultados.append({
        "tarea": "Integración exposición E (Simpson propio vs SciPy)",
        "referencia_externa": "scipy.integrate.simpson",
        "valor_propio": E_simp,
        "valor_referencia": E_scipy,
        "diff_abs": abs(E_simp - E_scipy),
        "diff_rel_pct": abs(E_simp - E_scipy) / E_scipy * 100.0,
        "unidad": "u·s",
    })

    # 5) EDO índice de riesgo R(t) vs solución analítica exacta y scipy.integrate.solve_ivp
    lam, S0, beta = 0.5, 0.85, 0.35
    f_edo = lambda t, R: -lam * R + float(entrada_analitica_S(t, S0=S0, beta=beta))
    R_exact = solucion_analitica_edo_riesgo(t_int, lam=lam, S0=S0, beta=beta, R0=0.0)
    R_eul, _ = euler_edo(f_edo, t_int, 0.0)
    R_heu, _ = heun_edo(f_edo, t_int, 0.0)
    R_rk4, _ = rk4_edo(f_edo, t_int, 0.0)
    sol_ivp = integrate.solve_ivp(f_edo, (0.0, 10.0), [0.0], t_eval=t_int, rtol=1e-11, atol=1e-13)
    R_ivp = sol_ivp.y[0]

    for nombre, R_num in [("Euler explícito", R_eul), ("Heun (RK2)", R_heu), ("Runge-Kutta 4 (RK4)", R_rk4)]:
        err_max = float(np.max(np.abs(R_num - R_exact)))
        resultados.append({
            "tarea": f"EDO índice de riesgo R(t) ({nombre})",
            "referencia_externa": "Solución analítica exacta",
            "valor_propio": float(R_num[-1]),
            "valor_referencia": float(R_exact[-1]),
            "diff_abs": err_max,
            "diff_rel_pct": err_max / float(np.max(np.abs(R_exact))) * 100.0,
            "unidad": "índice",
        })
    err_rk4_ivp = float(np.max(np.abs(R_rk4 - R_ivp)))
    resultados.append({
        "tarea": "EDO índice de riesgo R(t) (RK4 propio vs SciPy)",
        "referencia_externa": "scipy.integrate.solve_ivp",
        "valor_propio": float(R_rk4[-1]),
        "valor_referencia": float(R_ivp[-1]),
        "diff_abs": err_rk4_ivp,
        "diff_rel_pct": err_rk4_ivp / float(np.max(np.abs(R_ivp))) * 100.0,
        "unidad": "índice",
    })

    return resultados
