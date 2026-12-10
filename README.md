# Sistema Ciberfísico de Monitoreo y Localización IoT con Métodos Numéricos (Grupo 1 — Fase 2)

Proyecto Final de la asignatura **Métodos Numéricos (PAO 4)** — Carrera de Telemática, FIE, ESPOCH.
Integrantes (orden alfabético): Melany Bejarano, Cristian Inca, Jorge Nolivos, Alfonso Padilla (Líder), Melanie Riofrío.

## Arquitectura modular y correspondencia con los 6 componentes físicos

| Módulo | Responsabilidad | Componente físico modelado |
| :--- | :--- | :--- |
| `src/metodos_numericos/errores.py` | Épsilon IEEE 754, $E_a$, $\varepsilon_a$, $E_t$, filtro de mediana y EMA | HC-SR04 / ESP32 #2 WIDS |
| `src/metodos_numericos/raices.py` | Bisección, Secante y Newton-Raphson propios | Calibración RF y predicción $t^*$ |
| `src/metodos_numericos/sistemas_lineales.py` | Eliminación Gaussiana (pivoteo), Gauss-Seidel, Jacobi y $\kappa(M)$ | Trilateración 2D y Homografía DLT |
| `src/metodos_numericos/ajuste_interpolacion.py` | Mínimos Cuadrados OLS centrado, Lagrange, Newton y Spline cúbico natural | Router D-Link / ESP32 #1 (UDP) |
| `src/metodos_numericos/calculo_edo.py` | Diferencias finitas $O(h^2)$, Trapecio, Simpson 1/3 (+3/8), Euler, Heun y RK4 | HC-SR04 y Raspberry Pi 5 (EDO riesgo) |
| `src/modelo/propagacion.py` | Modelo log-distancia RF, absorción lineal y calibración OLS | Router D-Link DIR-615 + ESP32 #2 |
| `src/modelo/trilateracion.py` | Sistema linealizado 2D corregido y ecuaciones normales $M = A^TA$ | ESP32 #2 WIDS |
| `src/modelo/sensores_ciberfisicos.py` | Integración de los 6 sensores y homografía proyectiva $H$ ($3\times 3$) | HC-SR04, ESP32 #1/#2, Router, Cámara, RPi 5 |
| `src/modelo/riesgo_edo.py` | EDO $dR/dt = -\lambda R + S(t)$ y solución analítica exacta de validación | Raspberry Pi 5 |
| `src/experimentos/validacion_externa.py` | Verificación independiente contra soluciones analíticas y SciPy (solo contraste) | Validación externa |
| `src/experimentos/sensibilidad.py` | Sensibilidad a $\sigma_{\text{RSSI}}$, geometría $\kappa(M)$ y paso $h$ | Condicionamiento vs. Estabilidad |
| `src/experimentos/ejecutar_todo.py` | Ejecuta todos los ensayos, mide tiempos reales y exporta todas las tablas CSV | Reproducibilidad |
| `src/graficas/generar_figuras.py` | Regenera las 5 figuras del artículo IEEE a 300 DPI | Figuras 1 a 5 |
| `demo_vivo.py` | CLI interactiva para modificar parámetros en vivo durante la defensa | Defensa oral |
| `tests/test_metodos.py` | 4 suites de pruebas automáticas (solución conocida, casos límite y fallas) | Verificación |

## Instalación y ejecución reproducible

```bash
python -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 1. Ejecutar las pruebas automáticas
```bash
python -m unittest discover -s tests -v
```

### 2. Regenerar todas las tablas CSV, métricas de tiempo y figuras del artículo IEEE
```bash
python -m src.experimentos.ejecutar_todo
python -m src.graficas.generar_figuras
```
Las salidas se guardan automáticamente en `resultados/tablas/*.csv`, `resultados/resumen_resultados.json` y `resultados/figuras/fig1..fig5.png`.

### 3. Demostración en vivo (defensa oral)
```bash
python demo_vivo.py --tol 1e-6 --h 0.1 --lam 0.5 --sigma 1.0
# Ejemplo para mostrar inestabilidad algorítmica de Euler (lam*h > 2):
python demo_vivo.py --tol 1e-6 --h 0.9 --lam 2.5 --sigma 1.0
```

- Revisado por Melany Bejarano: correcciones de la Fase 1 y arquitectura de los seis componentes físicos del sistema ciberfísico.
