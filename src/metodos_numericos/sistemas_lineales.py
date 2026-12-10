"""Métodos propios para sistemas lineales: Eliminación Gaussiana, Gauss-Seidel y Jacobi."""
from __future__ import annotations
import math
import numpy as np
from .errores import error_absoluto, error_relativo_porcentual, error_verdadero


def numero_condicion(M: np.ndarray, norma=np.inf) -> float:
    """Calcula el número de condición kappa(M) = ||M|| * ||M^-1||."""
    A = np.asarray(M, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("La matriz debe ser cuadrada para calcular su condicionamiento.")
    if abs(np.linalg.det(A)) < 1e-15:
        return math.inf
    return float(np.linalg.norm(A, ord=norma) * np.linalg.norm(np.linalg.inv(A), ord=norma))


def es_diagonal_dominante(M: np.ndarray) -> bool:
    """Verifica dominancia diagonal estricta (condición suficiente, no necesaria)."""
    A = np.asarray(M, dtype=float)
    diag = np.abs(np.diag(A))
    suma_fuera = np.sum(np.abs(A), axis=1) - diag
    return bool(np.all(diag > suma_fuera))


def eliminacion_gaussiana(M: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Eliminación Gaussiana con pivoteo parcial implementada desde cero."""
    A = np.asarray(M, dtype=float).copy()
    b = np.asarray(C, dtype=float).copy()
    n = b.size
    if A.shape != (n, n):
        raise ValueError("Dimensiones incompatibles entre matriz M y vector C.")
    for k in range(n - 1):
        piv = k + int(np.argmax(np.abs(A[k:, k])))
        if abs(A[piv, k]) <= 1e-14:
            raise np.linalg.LinAlgError("Matriz singular o casi singular en pivoteo.")
        if piv != k:
            A[[k, piv]] = A[[piv, k]]
            b[[k, piv]] = b[[piv, k]]
        for i in range(k + 1, n):
            factor = A[i, k] / A[k, k]
            A[i, k:] -= factor * A[k, k:]
            b[i] -= factor * b[k]
    if abs(A[n - 1, n - 1]) <= 1e-14:
        raise np.linalg.LinAlgError("Matriz singular en sustitución regresiva.")
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
    return x


def _iterativo_lineal(
    M: np.ndarray,
    C: np.ndarray,
    x0: np.ndarray,
    tol: float,
    max_iter: int,
    modo: str,
    referencia: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    A = np.asarray(M, dtype=float)
    b = np.asarray(C, dtype=float)
    x = np.asarray(x0, dtype=float).copy()
    n = b.size
    if A.shape != (n, n) or x.shape != (n,):
        raise ValueError("Dimensiones incompatibles en método iterativo lineal.")
    if np.any(np.abs(np.diag(A)) <= 1e-14):
        raise ValueError("La diagonal principal contiene ceros; no se puede iterar.")
    if tol <= 0 or max_iter < 1:
        raise ValueError("Tolerancia o máximo de iteraciones inválidos.")

    hist: list[dict] = []
    norma_b = max(1.0, float(np.linalg.norm(b)))
    for k in range(1, max_iter + 1):
        nuevo = x.copy()
        for i in range(n):
            ref_izq = nuevo if modo == "gauss_seidel" else x
            s1 = float(np.dot(A[i, :i], ref_izq[:i]))
            s2 = float(np.dot(A[i, i + 1:], x[i + 1:]))
            nuevo[i] = (b[i] - s1 - s2) / A[i, i]
        ea = error_absoluto(nuevo, x)
        er_pct = error_relativo_porcentual(nuevo, x)
        res = float(np.linalg.norm(A @ nuevo - b))
        et, et_pct = (math.nan, math.nan) if referencia is None else error_verdadero(nuevo, referencia)
        hist.append({
            "k": k,
            "x": nuevo.tolist(),
            "ea": ea,
            "er_pct": er_pct,
            "residuo": res,
            "et": et,
            "et_pct": et_pct,
        })
        # Criterio de parada: error relativo entre vectores sucesivos <= tol y residuo acotado
        rel_vec = ea / max(1e-15, float(np.linalg.norm(nuevo)))
        if rel_vec <= tol and res <= norma_b * tol * 10.0:
            return nuevo, hist
        x = nuevo
    raise RuntimeError(f"{modo} no convergió en {max_iter} iteraciones.")


def gauss_seidel(
    M: np.ndarray,
    C: np.ndarray,
    x0: np.ndarray,
    tol: float = 1e-5,
    max_iter: int = 1000,
    referencia: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Método iterativo de Gauss-Seidel (actualización secuencial inmediata)."""
    return _iterativo_lineal(M, C, x0, tol, max_iter, "gauss_seidel", referencia)


def jacobi(
    M: np.ndarray,
    C: np.ndarray,
    x0: np.ndarray,
    tol: float = 1e-5,
    max_iter: int = 1000,
    referencia: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Método iterativo de Jacobi (actualización simultánea con vector previo)."""
    return _iterativo_lineal(M, C, x0, tol, max_iter, "jacobi", referencia)
