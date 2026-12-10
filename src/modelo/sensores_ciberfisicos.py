"""Modelos matemáticos de los 6 componentes físicos del sistema ciberfísico:
1) Sensor ultrasónico HC-SR04 (filtrado, derivación O(h^2), trayectoria y t*)
2) ESP32 #1 (adquisición y transporte UDP con jitter -> sincronización por interpolación)
3) Router D-Link DIR-615 (canal RF y calibración log-distancia OLS)
4) ESP32 #2 WIDS (EMA RSSI, raíces y trilateración 2D)
5) Cámara USB (homografía proyectiva H 3x3 DLT resuelta con Gauss propio)
6) Raspberry Pi 5 (fusión S(t), exposición acumulada E y EDO de riesgo R(t))
"""
from __future__ import annotations
import numpy as np
from src.metodos_numericos.sistemas_lineales import eliminacion_gaussiana, numero_condicion
from src.metodos_numericos.errores import filtro_mediana, suavizado_ema
from src.metodos_numericos.ajuste_interpolacion import (
    minimos_cuadrados_polinomial,
    evaluar_ols,
    spline_cubico_natural,
)
from src.metodos_numericos.calculo_edo import derivacion_finita_o2


# ---------------------------------------------------------------------------
# COMPONENTE 5: CÁMARA USB — HOMOGRAFÍA PROYECTIVA DLT (H 3x3)
# ---------------------------------------------------------------------------
def calcular_homografia_dlt(pts_px: np.ndarray, pts_m: np.ndarray) -> dict:
    """Estima H (3x3) con h_33 = 1 tal que [w*X, w*Y, w]^T = H [u, v, 1]^T
    usando Eliminación Gaussiana propia sobre el sistema DLT de 8x8 (o ecuaciones normales).
    """
    px = np.asarray(pts_px, dtype=float)
    pm = np.asarray(pts_m, dtype=float)
    if px.shape != pm.shape or px.shape[0] < 4 or px.shape[1] != 2:
        raise ValueError("Se requieren al menos 4 correspondencias (u,v) <-> (X,Y).")

    filas = []
    rhs = []
    for (u, v), (X, Y) in zip(px, pm):
        filas.append([u, v, 1.0, 0.0, 0.0, 0.0, -X * u, -X * v])
        rhs.append(X)
        filas.append([0.0, 0.0, 0.0, u, v, 1.0, -Y * u, -Y * v])
        rhs.append(Y)
    A = np.asarray(filas, dtype=float)
    b = np.asarray(rhs, dtype=float)

    if A.shape[0] == 8:
        h_vec = eliminacion_gaussiana(A, b)
        kappa = numero_condicion(A, norma=2)
    else:
        MtM = A.T @ A
        Mty = A.T @ b
        h_vec = eliminacion_gaussiana(MtM, Mty)
        kappa = numero_condicion(MtM, norma=2)

    H = np.array([
        [h_vec[0], h_vec[1], h_vec[2]],
        [h_vec[3], h_vec[4], h_vec[5]],
        [h_vec[6], h_vec[7], 1.0],
    ], dtype=float)
    return {"H": H, "kappa_dlt": kappa}


def proyectar_pixel_a_piso(H: np.ndarray, pts_px: np.ndarray) -> np.ndarray:
    """Proyecta píxeles (u, v) al plano métrico del piso (X, Y) en metros."""
    pts = np.atleast_2d(np.asarray(pts_px, dtype=float))
    homog = np.hstack([pts, np.ones((pts.shape[0], 1))])
    proj = (H @ homog.T).T
    if np.any(np.abs(proj[:, 2]) < 1e-12):
        raise ZeroDivisionError("Proyección homográfica en el infinito (w ≈ 0).")
    return proj[:, :2] / proj[:, 2:3]


# ---------------------------------------------------------------------------
# COMPONENTE 1 y 2: HC-SR04 + ESP32 #1 (SERIE TEMPORAL CON JITTER Y RUIDO)
# ---------------------------------------------------------------------------
def generar_escenario_intrusion_ciberfisica(
    t_total: float = 10.0,
    h: float = 0.1,
    semilla: int = 42,
    ruido_ultra_m: float = 0.04,
    ruido_cam_px: float = 2.5,
    ruido_rssi_db: float = 1.2,
) -> dict:
    """Genera un ensayo reproducible de 10 s (10 Hz) integrando los 6 componentes físicos:
    - Persona aproximándose al perímetro crítico (d_c = 1.0 m) con desaceleración suave.
    - HC-SR04 + ESP32 #1: lecturas con ruido gaussiano, 3 picos impulsivos y jitter UDP.
    - Cámara USB: trayectoria en píxeles (u, v) proyectada mediante homografía H.
    - Router D-Link + ESP32 #2 WIDS: tramas RSSI con ruido + suavizado EMA.
    """
    rng = np.random.default_rng(semilla)
    t_grid = np.round(np.arange(0.0, t_total + 1e-9, h), 6)
    N = t_grid.size

    # Trayectoria física real de referencia d_true(t) en metros (se acerca de 4.2 m a 0.65 m)
    d_true = 4.20 - 0.52 * t_grid + 0.0165 * (t_grid ** 2)
    v_true = -0.52 + 0.033 * t_grid
    a_true = np.full_like(t_grid, 0.033)

    # 1) HC-SR04 + ESP32 #1: timestamps asíncronos por jitter UDP (±18 ms)
    t_udp = t_grid.copy()
    jitter = rng.uniform(-0.018, 0.018, size=N - 2)
    t_udp[1:-1] = np.sort(t_grid[1:-1] + jitter)
    d_udp_true = 4.20 - 0.52 * t_udp + 0.0165 * (t_udp ** 2)
    d_ultra_crudo = d_udp_true + rng.normal(0.0, ruido_ultra_m, size=N)
    # Inyectar 3 picos atípicos típicos de rebotes del HC-SR04
    for idx_pico, salto in [(18, 1.35), (47, -0.95), (76, 1.20)]:
        if idx_pico < N:
            d_ultra_crudo[idx_pico] += salto

    # Filtrado de mediana en ESP32/RPi + sincronización a rejilla uniforme por Spline cúbico natural
    d_ultra_med = filtro_mediana(d_ultra_crudo, ventana=5)
    d_ultra_sync, info_spline = spline_cubico_natural(t_udp, d_ultra_med, t_grid)

    # 2) Cámara USB: homografía sobre cuadro de referencia 3x3 m
    pts_piso_ref = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]])
    # Perspectiva realista de cámara montada a 2.2 m de altura
    pts_px_ref = np.array([[110.0, 420.0], [530.0, 420.0], [455.0, 145.0], [185.0, 145.0]])
    hom = calcular_homografia_dlt(pts_px_ref, pts_piso_ref)
    H_inv = np.linalg.inv(hom["H"])

    # Posición 2D real de la persona en el piso (X, Y) moviéndose hacia (1.5, 0.4)
    x_true_2d = 1.50 + 0.25 * np.sin(0.35 * t_grid)
    y_true_2d = np.clip(d_true * 0.65, 0.2, 2.95)
    pts_real_2d = np.column_stack([x_true_2d, y_true_2d])
    # Proyectar a píxeles y añadir error de detección de MediaPipe/OpenCV
    pts_px_ideales = proyectar_pixel_a_piso(H_inv, pts_real_2d)
    pts_px_medidos = pts_px_ideales + rng.normal(0.0, ruido_cam_px, size=pts_px_ideales.shape)
    pts_cam_m = proyectar_pixel_a_piso(hom["H"], pts_px_medidos)
    # Distancia de la cámara hacia la zona protegida centrada en (1.5, 0.0)
    d_cam = np.linalg.norm(pts_cam_m - np.array([1.5, 0.0]), axis=1)

    # 3) Router D-Link + ESP32 #2 WIDS: RSSI del dispositivo del intruso
    rssi_true = -40.0 - 10.0 * 2.75 * np.log10(np.maximum(d_true, 0.35))
    rssi_crudo = rssi_true + rng.normal(0.0, ruido_rssi_db, size=N)
    rssi_ema = suavizado_ema(rssi_crudo, alpha=0.30)

    # 4) Raspberry Pi 5: normalización de puntuaciones en [0, 1] y fusión S(t)
    d_max = 4.5
    s_u = np.clip(1.0 - d_ultra_sync / d_max, 0.0, 1.0)
    s_v = np.clip(1.0 - d_cam / 3.5, 0.0, 1.0)
    s_f = np.clip((rssi_ema - (-72.0)) / ((-42.0) - (-72.0)), 0.0, 1.0)

    w_u, w_v, w_f = 0.45, 0.35, 0.20
    S_t = w_u * s_u + w_v * s_v + w_f * s_f

    # Derivación numérica O(h^2) sobre señal ultrasónica sincronizada y suavizada con OLS cuadrático
    ols_traj = minimos_cuadrados_polinomial(t_grid, d_ultra_sync, grado=2)
    d_ols = evaluar_ols(ols_traj, t_grid)
    v_num, a_num = derivacion_finita_o2(d_ols, h)

    return {
        "t_grid": t_grid,
        "t_udp": t_udp,
        "h": h,
        "d_true": d_true,
        "v_true": v_true,
        "a_true": a_true,
        "d_ultra_crudo": d_ultra_crudo,
        "d_ultra_med": d_ultra_med,
        "d_ultra_sync": d_ultra_sync,
        "d_ols": d_ols,
        "ols_traj": ols_traj,
        "v_num": v_num,
        "a_num": a_num,
        "homografia": hom,
        "pts_real_2d": pts_real_2d,
        "pts_cam_m": pts_cam_m,
        "d_cam": d_cam,
        "rssi_true": rssi_true,
        "rssi_crudo": rssi_crudo,
        "rssi_ema": rssi_ema,
        "s_u": s_u,
        "s_v": s_v,
        "s_f": s_f,
        "S_t": S_t,
        "info_spline": info_spline,
    }
