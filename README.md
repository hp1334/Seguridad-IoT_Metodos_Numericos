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

## Aporte académico — Guía de exposición de Melany Bejarano (diapositivas 2 y 3)

Esta síntesis acompaña la presentación de la Fase 2 del Grupo 1 y explica dos temas: **la evolución del trabajo desde la Fase 1** y **la correspondencia entre los seis componentes físicos y los métodos numéricos**. Se basa en la matriz de correcciones (Anexo A), el artículo técnico IEEE y las diapositivas asignadas.

### Diapositiva 2. Evolución y mejoras de la Fase 1

La primera fase planteó la estimación de distancias mediante la intensidad de señal Wi-Fi (RSSI) y la localización bidimensional mediante trilateración. En la segunda fase el grupo amplió ese planteamiento para analizar señales a lo largo del tiempo, comparar métodos y modelar un índice de riesgo perimetral.

Las mejoras documentadas se organizan así:

1. **Formulación matemática:** se presenta la ecuación euclidiana de trilateración y su forma linealizada para construir sistemas de ecuaciones.
2. **Objetivos específicos:** se consolidaron cuatro objetivos orientados a las mejoras de Fase 1, el modelado de los componentes, la comparación de métodos y la validación.
3. **Comparación de algoritmos:** Bisección, Secante y Newton-Raphson para raíces; Jacobi, Gauss-Seidel y Eliminación Gaussiana para sistemas lineales.
4. **Evidencia cuantitativa:** tablas de iteraciones, error absoluto, error relativo, residuos y figuras de convergencia.
5. **Métodos del segundo hemiciclo:** mínimos cuadrados (OLS), interpolación polinómica y spline cúbico natural, diferenciación finita, integración numérica y resolución de EDO.
6. **Presentación y reproducibilidad:** código modular, pruebas automatizadas, generación de figuras y artículo organizado en formato IEEEtran.

### Diapositiva 3. Función de los seis componentes del sistema

| Componente | Función en la arquitectura | Método numérico relacionado |
| --- | --- | --- |
| **Sensor HC-SR04** | Obtener distancias radiales a lo largo del tiempo. | Mediana móvil, mínimos cuadrados y diferencias finitas para estudiar la aproximación. |
| **ESP32 #1 (nodo de adquisición)** | Transmitir muestras y marcas de tiempo mediante UDP. | Remuestreo temporal e interpolación por spline cúbico natural. |
| **Router D-Link DIR-615** | Proporcionar la red local y el entorno de propagación Wi-Fi. | Calibración del modelo log-distancia RSSI mediante mínimos cuadrados ordinarios (OLS). |
| **ESP32 #2 (WIDS)** | Observar tramas inalámbricas, direcciones MAC y potencia RSSI. | Suavizado exponencial (EMA), estimación de distancias mediante raíces y modelo de trilateración 2D. |
| **Cámara USB** | Registrar puntos en la imagen para relacionarlos con el plano del suelo. | Homografía proyectiva (DLT) y resolución de sistemas por Eliminación Gaussiana. |
| **Raspberry Pi 5** | Centralizar el procesamiento y el modelo de fusión de señales. | Integración por Trapecio y Simpson; EDO de riesgo mediante Euler, Heun y RK4. |

### Idea principal para la exposición

La **Fase 1** estableció los cálculos iniciales de distancia y posición. La **Fase 2** organiza esos cálculos en una arquitectura ciberfísica y suma herramientas para calibrar mediciones, reconstruir trayectorias, comparar precisión y estudiar el comportamiento temporal del riesgo. Cada dispositivo cumple una función específica y se relaciona con al menos un procedimiento matemático del curso.

**Material de consulta:** `MN_Matriz_G1.pdf` (Anexo A), `MN_Proyecto_G1_Padilla.pdf` (Secciones I y III, Tabla I) y `diapos métodods.pdf` (diapositivas 2 y 3).
