# Deteccion de regiones enfermas en hojas de cafe

Proyecto final del curso de Inteligencia Artificial (UNIMAG). Clasifica regiones de hojas de cafe
en **lesion** (dano del minador, *bicho mineiro*) o **sana**, con caracteristicas extraidas con OpenCV,
4 modelos de ML clasico, un MLP y una CNN.

## Estructura

```
.
├── data/
│   ├── raw/          Fotos originales del dataset (no se suben; ver "Datos")
│   ├── interim/      recortes/{lesion,sana} revisados a mano + caracteristicas_regiones.csv
│   └── processed/    dataset_regiones.csv (X, Y, One-Hot, division por hoja); lo genera el notebook 02
├── notebooks/
│   ├── 01_extraccion_regiones.ipynb   Segmentacion de la hoja, regiones candidatas y caracteristicas
│   ├── 02_construir_dataframe.ipynb   Etiquetas revisadas, balanceo, X/Y y division train/test
│   ├── 03_modelos_clasicos.ipynb      SVM, KNN, Arbol y Regresion logistica (por separado, sin ensambles)
│   ├── 04_mlp.ipynb                   MLP con las 16 caracteristicas
│   ├── 05_cnn.ipynb                   CNN con los recortes de 64x64
│   ├── 06_comparacion.ipynb           Tabla comparativa de los 6 modelos (lee los CSV de reports/)
│   └── 0X_*.py                        Mismo codigo de cada notebook como script (celdas "# %%")
├── src/
│   ├── procesamiento.py               Funciones de OpenCV del notebook 01 (mismo procesamiento que en entrenamiento)
│   └── inferencia.py                  Script de prueba del profesor
├── models/           4 modelos clasicos .joblib, escalador_mlp.joblib, modelo_mlp.keras y modelo_cnn.keras
├── reports/
│   ├── metricas_*.csv / pruebas_*.csv Metricas del conjunto de prueba y pruebas de hiperparametros
│   ├── figuras/                       Matrices de confusion, curvas, pruebas y comparaciones
│   └── inferencia/                    Figuras que guarda el script de inferencia
├── docs/
│   ├── proyecto/     Plan oficial del proyecto
│   └── revision/     Instrucciones y dudas del etiquetado manual
├── ejemplos/         3 fotos del conjunto de prueba para probar el script de inferencia
├── entrega_final/    Informe (Word), presentacion (PowerPoint) y guion de la exposicion
└── requirements.txt
```

Orden de ejecucion: 02 → 03 → 04 → 05 → 06 (el 01 solo si se rehacen los recortes, ver "Datos").

## Prueba del profesor (inferencia)

Con el `.venv` activo, desde la carpeta del proyecto:

```bash
python src/inferencia.py ruta/de/la/imagen.jpg
```

Para probarlo de inmediato con las fotos de `ejemplos/` (son hojas del conjunto de prueba: ninguna
region de esas hojas se uso para entrenar):

```bash
python src/inferencia.py ejemplos/bicho_mineiro203.jpg
python src/inferencia.py ejemplos/bicho_mineiro4.jpg
python src/inferencia.py ejemplos/bicho_mineiro152.jpg
```

El script carga los 6 modelos guardados, procesa la imagen con OpenCV **igual que en el
entrenamiento** (segmenta la hoja, busca las regiones de tejido no verde y saca de cada una las
16 caracteristicas y el recorte de 64x64) y clasifica cada region con los 6 modelos **por
separado** (sin votacion, el proyecto no permite ensambles). Imprime la clase de cada region
(con la confianza en el MLP y la CNN) y muestra una figura con un panel por modelo: recuadro rojo
= lesion, verde = sana y contorno azul = hoja detectada. La figura se guarda en `reports/inferencia/`.

Limitaciones: los modelos se entrenaron con fotos de **una sola hoja sobre un fondo claro y
uniforme**; con fondos complejos la segmentacion puede fallar. Solo se clasifican las regiones
que encuentra OpenCV, por eso la metrica que mejor describe esta prueba es la de "solo
candidatas" (ver la seccion de resultados).

## Resultados de los 6 modelos

Conjunto de prueba: 652 regiones de 59 hojas que no se usaron para entrenar (326 lesion, 326 sana).
Tabla completa en `reports/comparacion_modelos.csv` (notebook 06).

| Puesto | Modelo | Entrada | Accuracy | Precision lesion | Recall lesion | F1 macro | F1 macro candidatas |
|---|---|---|---|---|---|---|---|
| 1 | CNN | recorte 64x64 | 0.989 | 0.997 | 0.982 | 0.989 | 0.939 |
| 2 | SVM | 16 caracteristicas | 0.983 | 0.988 | 0.979 | 0.983 | 0.912 |
| 3 | MLP | 16 caracteristicas | 0.980 | 0.988 | 0.972 | 0.980 | 0.897 |
| 4 | KNN | 16 caracteristicas | 0.979 | 0.988 | 0.969 | 0.979 | 0.890 |
| 5 | Arbol de decision | 16 caracteristicas | 0.972 | 0.981 | 0.963 | 0.972 | 0.856 |
| 6 | Regresion logistica | 16 caracteristicas | 0.966 | 0.972 | 0.960 | 0.966 | 0.850 |

### Detalle de los modelos clasicos

Hiperparametros elegidos con validacion cruzada de 5 grupos por hoja (`GroupKFold`).

| Modelo | Mejores parametros | Accuracy | Precision lesion | Recall lesion | F1 macro |
|---|---|---|---|---|---|
| SVM (RBF) | C=10, gamma=scale | 0.983 | 0.988 | 0.979 | 0.983 |
| KNN | k=5, uniform | 0.979 | 0.988 | 0.969 | 0.979 |
| Arbol de decision | entropy, max_depth=7 | 0.972 | 0.981 | 0.963 | 0.972 |
| Regresion logistica | C=10 | 0.966 | 0.972 | 0.960 | 0.966 |

**Ojo al interpretar:** casi todas las regiones "sana" son parches de tejido verde (`_s`), muy faciles
de separar; solo con `proporcion_mancha < 0.05` ya se acierta el 94 %. La prueba exigente es la de
las regiones candidatas (`_c`, manchas encontradas por OpenCV): ahi el F1 macro baja a 0.85-0.91
(SVM 0.912), con solo 29 candidatas sanas en prueba.

## Como ver los modelos

- **Sin ejecutar nada:** abrir `notebooks/03_modelos_clasicos.ipynb` (ya tiene las salidas), las
  imagenes de `reports/figuras/` y la tabla `reports/metricas_clasicos.csv`.
- **Por dentro:** los `.joblib` son binarios; se cargan desde Python con el `.venv` activo:

```python
import joblib
modelo = joblib.load("models/modelo_svm.joblib")
print(modelo)               # Pipeline: StandardScaler + SVC
print(modelo.get_params())  # todos los hiperparametros
```

Cada modelo recibe las 16 columnas de `NOMBRES_X` (en ese orden) y devuelve 0 = lesion, 1 = sana.

## Instalacion

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

**Usar Python 3.13:** `tensorflow==2.21.0` no tiene version para Python 3.14. Los notebooks 01-03
(OpenCV y scikit-learn) si funcionan con 3.14. En VS Code, elegir el kernel `.venv` al abrir los notebooks. Los notebooks usan rutas relativas
a su propia carpeta (`../data/...`).

## Datos

Dataset: *Disease and pest in coffee leaves* (Kaggle:
https://www.kaggle.com/datasets/alvarole/coffee-leaves-disease), publicado por los autores de
Carneiro, Silva y Faulin (2021), *Artificial intelligence for detection and quantification of rust
and leaf miner in coffee crop* (arXiv:2103.11241). Se uso la carpeta `Hoja`: 196 fotos de 4000 x 2250
px con bicho mineiro. Para volver a correr el notebook 01, copiar esa carpeta en `data/raw/Hoja`.

**No volver a correr el notebook 01 sobre `data/interim`:** sobrescribe los recortes que ya se
revisaron a mano. Las etiquetas finales son las carpetas de `data/interim/recortes`, corregidas
segun `docs/revision/INSTRUCCIONES_REVISION.txt`; el historial de git registra cada correccion.

Resultado de la revision manual: 131 de 2348 recortes cambiaron respecto a la sugerencia automatica
(129 de sana a lesion, 2 de lesion a sana). Clases finales: 1183 lesion (50.4 %) y 1165 sana (49.6 %).
