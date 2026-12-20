# Detección de regiones enfermas en hojas de café

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow/Keras](https://img.shields.io/badge/TensorFlow%2FKeras-2.21%20%2F%203.15-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?logo=opencv&logoColor=white)

Detección de lesiones del minador (*bicho mineiro*) en fotos de hojas de café: OpenCV encuentra las
regiones candidatas y 6 modelos las clasifican por separado. El mejor modelo es la **CNN**, con
**F1 macro de 0.989** en el conjunto de prueba (0.939 en las regiones candidatas, la prueba más exigente).

![Ejemplo de inferencia: regiones detectadas y clasificadas por los 6 modelos](reports/inferencia/resultado_bicho_mineiro203.png)

Proyecto final del curso de Inteligencia Artificial (UNIMAG). Clasifica regiones de hojas de café
en **lesión** (daño del minador, *bicho mineiro*) o **sana**, con características extraídas con OpenCV,
4 modelos de ML clásico, un MLP y una CNN.

## Estructura

```
.
├── data/
│   ├── raw/          Fotos originales del dataset (no se suben; ver "Datos")
│   ├── interim/      recortes/{lesion,sana} revisados a mano + caracteristicas_regiones.csv
│   └── processed/    dataset_regiones.csv (X, Y, One-Hot, división por hoja); lo genera el notebook 02
├── notebooks/
│   ├── 01_extraccion_regiones.ipynb   Segmentación de la hoja, regiones candidatas y características
│   ├── 02_construir_dataframe.ipynb   Etiquetas revisadas, balanceo, X/Y y división train/test
│   ├── 03_modelos_clasicos.ipynb      SVM, KNN, Árbol y Regresión logística (por separado, sin ensambles)
│   ├── 04_mlp.ipynb                   MLP con las 16 características
│   ├── 05_cnn.ipynb                   CNN con los recortes de 64x64
│   ├── 06_comparacion.ipynb           Tabla comparativa de los 6 modelos (lee los CSV de reports/)
│   └── 0X_*.py                        Mismo código de cada notebook como script (celdas "# %%")
├── src/
│   ├── procesamiento.py               Funciones de OpenCV del notebook 01 (mismo procesamiento que en entrenamiento)
│   └── inferencia.py                  Script de inferencia sobre una imagen
├── models/           4 modelos clásicos .joblib, escalador_mlp.joblib, modelo_mlp.keras y modelo_cnn.keras
├── reports/
│   ├── metricas_*.csv / pruebas_*.csv Métricas del conjunto de prueba y pruebas de hiperparámetros
│   ├── figuras/                       Matrices de confusión, curvas, pruebas y comparaciones
│   └── inferencia/                    Figuras que guarda el script de inferencia
├── docs/
│   └── revision/     Instrucciones y dudas del etiquetado manual
├── ejemplos/         3 fotos del conjunto de prueba para probar el script de inferencia
├── entrega_final/    Informe (Word) y presentación (PowerPoint)
└── requirements.txt
```

Orden de ejecución: 02 → 03 → 04 → 05 → 06 (el 01 solo si se rehacen los recortes, ver "Datos").

## Inferencia sobre una imagen

Con el `.venv` activo, desde la carpeta del proyecto:

```bash
python src/inferencia.py ruta/de/la/imagen.jpg
```

Para probarlo de inmediato con las fotos de `ejemplos/` (son hojas del conjunto de prueba: ninguna
región de esas hojas se usó para entrenar):

```bash
python src/inferencia.py ejemplos/bicho_mineiro203.jpg
python src/inferencia.py ejemplos/bicho_mineiro4.jpg
python src/inferencia.py ejemplos/bicho_mineiro152.jpg
```

El script carga los 6 modelos guardados, procesa la imagen con OpenCV **igual que en el
entrenamiento** (segmenta la hoja, busca las regiones de tejido no verde y saca de cada una las
16 características y el recorte de 64x64) y clasifica cada región con los 6 modelos **por
separado** (sin votación, el proyecto no permite ensambles). Imprime la clase de cada región
(con la confianza en el MLP y la CNN) y muestra una figura con un panel por modelo: recuadro rojo
= lesión, verde = sana y contorno azul = hoja detectada. La figura se guarda en `reports/inferencia/`.

Limitaciones: los modelos se entrenaron con fotos de **una sola hoja sobre un fondo claro y
uniforme**; con fondos complejos la segmentación puede fallar. Solo se clasifican las regiones
que encuentra OpenCV, por eso la métrica que mejor describe esta prueba es la de "solo
candidatas" (ver la sección de resultados).

## Resultados de los 6 modelos

Conjunto de prueba: 652 regiones de 59 hojas que no se usaron para entrenar (326 lesión, 326 sana).
Tabla completa en `reports/comparacion_modelos.csv` (notebook 06).

| Puesto | Modelo | Entrada | Accuracy | Precisión lesión | Recall lesión | F1 macro | F1 macro candidatas |
|---|---|---|---|---|---|---|---|
| 1 | CNN | recorte 64x64 | 0.989 | 0.997 | 0.982 | 0.989 | 0.939 |
| 2 | SVM | 16 características | 0.983 | 0.988 | 0.979 | 0.983 | 0.912 |
| 3 | MLP | 16 características | 0.980 | 0.988 | 0.972 | 0.980 | 0.897 |
| 4 | KNN | 16 características | 0.979 | 0.988 | 0.969 | 0.979 | 0.890 |
| 5 | Árbol de decisión | 16 características | 0.972 | 0.981 | 0.963 | 0.972 | 0.856 |
| 6 | Regresión logística | 16 características | 0.966 | 0.972 | 0.960 | 0.966 | 0.850 |

### Detalle de los modelos clásicos

Hiperparámetros elegidos con validación cruzada de 5 grupos por hoja (`GroupKFold`).

| Modelo | Mejores parámetros | Accuracy | Precisión lesión | Recall lesión | F1 macro |
|---|---|---|---|---|---|
| SVM (RBF) | C=10, gamma=scale | 0.983 | 0.988 | 0.979 | 0.983 |
| KNN | k=5, uniform | 0.979 | 0.988 | 0.969 | 0.979 |
| Árbol de decisión | entropy, max_depth=7 | 0.972 | 0.981 | 0.963 | 0.972 |
| Regresión logística | C=10 | 0.966 | 0.972 | 0.960 | 0.966 |

**Ojo al interpretar:** casi todas las regiones "sana" son parches de tejido verde (`_s`), muy fáciles
de separar; solo con `proporcion_mancha < 0.05` ya se acierta el 94 %. La prueba exigente es la de
las regiones candidatas (`_c`, manchas encontradas por OpenCV): ahí el F1 macro baja a 0.85-0.91
(SVM 0.912), con solo 29 candidatas sanas en prueba.

## Cómo ver los modelos

- **Sin ejecutar nada:** abrir `notebooks/03_modelos_clasicos.ipynb` (ya tiene las salidas), las
  imágenes de `reports/figuras/` y la tabla `reports/metricas_clasicos.csv`.
- **Por dentro:** los `.joblib` son binarios; se cargan desde Python con el `.venv` activo:

```python
import joblib
modelo = joblib.load("models/modelo_svm.joblib")
print(modelo)               # Pipeline: StandardScaler + SVC
print(modelo.get_params())  # todos los hiperparámetros
```

Cada modelo recibe las 16 columnas de `NOMBRES_X` (en ese orden) y devuelve 0 = lesión, 1 = sana.

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
python -m pip install -r requirements.txt
```

**Usar Python 3.13:** `tensorflow==2.21.0` no tiene versión para Python 3.14. Los notebooks 01-03
(OpenCV y scikit-learn) sí funcionan con 3.14. En VS Code, elegir el kernel `.venv` al abrir los notebooks. Los notebooks usan rutas relativas
a su propia carpeta (`../data/...`).

## Datos

Dataset: *Disease and pest in coffee leaves* (Kaggle:
https://www.kaggle.com/datasets/alvarole/coffee-leaves-disease), publicado por los autores de
Carneiro, Silva y Faulin (2021), *Artificial intelligence for detection and quantification of rust
and leaf miner in coffee crop* (arXiv:2103.11241). Se usó la carpeta `Hoja`: 196 fotos de 4000 x 2250
px con bicho mineiro. Para volver a correr el notebook 01, copiar esa carpeta en `data/raw/Hoja`.

**No volver a correr el notebook 01 sobre `data/interim`:** sobrescribe los recortes que ya se
revisaron a mano. Las etiquetas finales son las carpetas de `data/interim/recortes`, corregidas
según `docs/revision/INSTRUCCIONES_REVISION.txt`; el historial de git registra cada corrección.

Resultado de la revisión manual: 131 de 2348 recortes cambiaron respecto a la sugerencia automática
(129 de sana a lesión, 2 de lesión a sana). Clases finales: 1183 lesión (50.4 %) y 1165 sana (49.6 %).

### Licencia del dataset

En Kaggle, el dataset figura con la licencia **"Data files © Original Authors"**: no tiene una
licencia abierta y los derechos de las imágenes pertenecen a sus autores (Alvaro Leandro Cavalcante
Carneiro, Lucas de Brito Silva y Marisa Silveira Almeida Renaud Faulin). En este proyecto se usan
solo con fines académicos, no comerciales. Las fotos originales no se incluyen en el repositorio;
solo los recortes derivados de ellas (`data/interim/recortes`). Si usas los datos, cita la fuente:

> Carneiro, A. L. C., Silva, L. B., & Faulin, M. S. A. R. (2021). *Artificial intelligence for
> detection and quantification of rust and leaf miner in coffee crop*. arXiv:2103.11241.
> Dataset: https://www.kaggle.com/datasets/alvarole/coffee-leaves-disease

## Equipo

- Jose Rodriguez
- Robert González
- Esteban Puello
- Laura Perez

## Contexto académico

Proyecto final del curso de Inteligencia Artificial, Universidad del Magdalena (UNIMAG), periodo
2026-2. Requisitos del curso: extracción de características con OpenCV, 4 modelos de ML clásico
evaluados por separado (sin ensambles), un MLP y una CNN con ajuste de hiperparámetros y
regularización, matrices de confusión para cada modelo y un script de inferencia sobre una imagen.
