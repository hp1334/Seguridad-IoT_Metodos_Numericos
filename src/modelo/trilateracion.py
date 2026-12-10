"""Trilateración 2D corregida (ecuaciones normales M = A^T A, C = A^T b)."""
from __future__ import annotations
import numpy as np
from src.metodos_numericos.sistemas_lineales import numero_condicion, es_diagonal_dominante


def ensamblar_trilateracion(anclas: np.ndarray, distancias: np.ndarray) -> dict:
    """Construye el sistema linealizado exacto a partir de:
        (x - x_i)^2 + (y - y_i)^2 = d_i^2
    Restando la ecuación del ancla pivote N = len(anclas)-1:
        2(x_N - x_i) x + 2(y_N - y_i) y = d_i^2 - d_N^2 + x_N^2 - x_i^2 + y_N^2 - y_i^2
    y forma el sistema normal M X = C con M = A^T A y C = A^T b.
    """
    P = np.asarray(anclas, dtype=float)
    d = np.asarray(distancias, dtype=float)
    if P.ndim != 2 or P.shape[1] != 2 or P.shape[0] < 3:
        raise ValueError("Se requieren al menos 3 anclas 2D (matriz N x 2).")
    if d.shape != (P.shape[0],) or np.any(d <= 0):
        raise ValueError("Vector de distancias inválido o con valores no positivos.")

    piv = P[-1]
    d_piv = d[-1]
    A = 2.0 * (piv - P[:-1])
    b = (d[:-1] ** 2 - d_piv ** 2) + (piv[0] ** 2 - P[:-1, 0] ** 2) + (piv[1] ** 2 - P[:-1, 1] ** 2)

    rango = int(np.linalg.matrix_rank(A))
    if rango < 2:
        raise ValueError("Geometría degenerada: las anclas son colineales (rango(A) < 2).")

    M = A.T @ A
    C = A.T @ b
    return {
        "A": A,
        "b": b,
        "M": M,
        "C": C,
        "kappa_inf": numero_condicion(M, norma=np.inf),
        "kappa_2": numero_condicion(M, norma=2),
        "diag_dominante": es_diagonal_dominante(M),
    }
