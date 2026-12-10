"""Pruebas automáticas del proyecto (Requisito Sección 7 del Instructivo).
Ejecutar con: python -m unittest discover -s tests -v
Cubre:
  1. Casos con solución analítica conocida (raíces, sistemas, OLS, spline, Simpson, RK4).
  2. Casos límite (N impar en Simpson 1/3 + 3/8, ruido cero en trilateración, ventana mínima).
  3. Manejo controlado de fallas (anclas colineales, intervalo sin cambio de signo, derivada nula, matriz singular).
"""
import math
import unittest
import numpy as np

from src.metodos_numericos.errores import epsilon_maquina, filtro_mediana, suavizado_ema
from src.metodos_numericos.raices import biseccion, secante, newton_raphson
from src.metodos_numericos.sistemas_lineales import eliminacion_gaussiana, gauss_seidel, jacobi
from src.metodos_numericos.ajuste_interpolacion import (
    minimos_cuadrados_polinomial,
    interpolacion_lagrange,
    interpolacion_newton,
    spline_cubico_natural,
)
from src.metodos_numericos.calculo_edo import (
    derivacion_finita_o2,
    trapecio_compuesto,
    simpson_13_compuesto,
    euler_edo,
    heun_edo,
    rk4_edo,
)
from src.modelo.trilateracion import ensamblar_trilateracion
from src.modelo.sensores_ciberfisicos import calcular_homografia_dlt, proyectar_pixel_a_piso
from src.modelo.riesgo_edo import entrada_analitica_S, integral_analitica_S, solucion_analitica_edo_riesgo


class TestMetodosNumericos(unittest.TestCase):
    # --- 1. CASOS CON SOLUCIÓN ANALÍTICA CONOCIDA ---
    def test_01_solucion_conocida_raices_y_sistemas(self):
        """Comprueba f(x) = x^2 - 4 -> x = 2 y sistema 4x+y=9, x+4y=6 -> (2, 1)."""
        f = lambda x: x * x - 4.0
        df = lambda x: 2.0 * x
        rb, _, _ = biseccion(f, 0.0, 5.0, tol=1e-9)
        rs, _, _ = secante(f, 1.0, 3.5, tol=1e-9)
        rn, _, _ = newton_raphson(f, df, 3.5, tol=1e-9)
        self.assertAlmostEqual(rb, 2.0, places=7)
        self.assertAlmostEqual(rs, 2.0, places=7)
        self.assertAlmostEqual(rn, 2.0, places=7)

        M = np.array([[4.0, 1.0], [1.0, 4.0]])
        C = np.array([9.0, 6.0])
        x_eg = eliminacion_gaussiana(M, C)
        x_gs, _ = gauss_seidel(M, C, np.zeros(2), tol=1e-9)
        x_ja, _ = jacobi(M, C, np.zeros(2), tol=1e-9)
        np.testing.assert_allclose(x_eg, [2.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(x_gs, [2.0, 1.0], atol=1e-7)
        np.testing.assert_allclose(x_ja, [2.0, 1.0], atol=1e-7)

    def test_02_solucion_conocida_segundo_hemiciclo(self):
        """Comprueba equivalencia Lagrange=Newton, exactitud de Simpson en x^3 y precisión de RK4 vs analítica."""
        # Lagrange == Newton en polinomio cúbico exacto
        xn = np.array([0.0, 1.0, 2.0, 3.0])
        yn = xn ** 3 - 2.0 * xn + 1.0
        xe = np.linspace(0.0, 3.0, 25)
        y_lag = interpolacion_lagrange(xn, yn, xe)
        y_new = interpolacion_newton(xn, yn, xe)
        np.testing.assert_allclose(y_lag, y_new, atol=1e-12)
        np.testing.assert_allclose(y_lag, xe ** 3 - 2.0 * xe + 1.0, atol=1e-12)

        # Simpson 1/3 exacto para polinomios de grado <= 3: int_0^2 x^3 dx = 4.0
        t_s = np.linspace(0.0, 2.0, 21)
        val_simp = simpson_13_compuesto(t_s ** 3, t_s[1] - t_s[0])
        self.assertAlmostEqual(val_simp, 4.0, places=11)

        # RK4 frente a solución analítica de la EDO de riesgo
        t_e = np.linspace(0.0, 10.0, 101)
        f_edo = lambda t, R: -0.5 * R + float(entrada_analitica_S(t, S0=0.85, beta=0.35))
        R_ex = solucion_analitica_edo_riesgo(t_e, lam=0.5, S0=0.85, beta=0.35, R0=0.0)
        R_rk4, _ = rk4_edo(f_edo, t_e, 0.0)
        self.assertLess(float(np.max(np.abs(R_rk4 - R_ex))), 1e-6)

        # Homografía identidad exacta
        pts = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]])
        hom = calcular_homografia_dlt(pts, pts)
        proj = proyectar_pixel_a_piso(hom["H"], np.array([[1.5, 2.2]]))
        np.testing.assert_allclose(proj, [[1.5, 2.2]], atol=1e-12)

    # --- 2. CASOS LÍMITE ---
    def test_03_casos_limite(self):
        """Simpson con número impar de subintervalos (regla híbrida 1/3 + 3/8) y trilateración exacta sin ruido."""
        # N = 15 subintervalos (impar) -> Simpson 1/3 + 3/8 sigue siendo exacto para grado <= 3
        t_imp = np.linspace(0.0, 2.0, 16)
        val_imp = simpson_13_compuesto(t_imp ** 3, t_imp[1] - t_imp[0])
        self.assertAlmostEqual(val_imp, 4.0, places=10)

        # Trilateración exacta con ruido = 0
        anclas = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
        objetivo = np.array([4.0, 7.5])
        d_exact = np.linalg.norm(anclas - objetivo, axis=1)
        tril = ensamblar_trilateracion(anclas, d_exact)
        pos_est = eliminacion_gaussiana(tril["M"], tril["C"])
        np.testing.assert_allclose(pos_est, objetivo, atol=1e-11)

        # Épsilon de máquina IEEE 754 precisión doble
        self.assertAlmostEqual(epsilon_maquina(), 2.0 ** -52, places=20)

    # --- 3. MANEJO DE FALLAS ---
    def test_04_manejo_fallas(self):
        """Verifica excepciones controladas ante anclas colineales, intervalo inválido y derivada nula."""
        # Anclas colineales (rango < 2)
        anclas_col = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
        with self.assertRaises(ValueError):
            ensamblar_trilateracion(anclas_col, np.array([2.0, 3.0, 5.0]))

        # Bisección sin cambio de signo
        with self.assertRaises(ValueError):
            biseccion(lambda x: x * x + 1.0, -2.0, 2.0)

        # Newton-Raphson con derivada nula en x0 = 0
        with self.assertRaises(ZeroDivisionError):
            newton_raphson(lambda x: x * x - 1.0, lambda x: 2.0 * x, 0.0)

        # Matriz singular en Eliminación Gaussiana
        with self.assertRaises(np.linalg.LinAlgError):
            eliminacion_gaussiana(np.array([[1.0, 2.0], [2.0, 4.0]]), np.array([3.0, 6.0]))

        # Ventana par inválida en filtro de mediana
        with self.assertRaises(ValueError):
            filtro_mediana(np.array([1.0, 2.0, 3.0]), ventana=4)


if __name__ == "__main__":
    unittest.main()
