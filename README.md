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
│   └── 03_modelos_clasicos.py         Mismo codigo del notebook 03 como script (celdas "# %%")
├── models/           modelo_svm / modelo_knn / modelo_arbol / modelo_logistica .joblib (los genera el 03)
├── reports/
│   ├── metricas_clasicos.csv          Tabla comparativa del conjunto de prueba
│   └── figuras/                       Matrices de confusion, comparacion e importancia de caracteristicas
├── docs/
│   ├── proyecto/     Plan oficial y resumen del grupo
│   ├── profesor/     Notas de los videos y codigo de clase reconstruido (MLP y CNN)
│   └── revision/     Instrucciones y dudas del etiquetado manual
└── requirements.txt
```

Orden de ejecucion: 02 → 03 (el 01 solo si se rehacen los recortes, ver "Datos").

Pendiente: notebook 04 (MLP y CNN, modelos `.keras`), `src/` (script de inferencia para el
profesor) e informe y presentacion en `reports/`.

## Resultados de los modelos clasicos

Conjunto de prueba: 652 regiones de 59 hojas que no se usaron para entrenar (326 lesion, 326 sana).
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

Dataset: *Disease and pest in coffee leaves* (196 fotos de hojas con bicho mineiro). Para volver a
correr el notebook 01, copiar la carpeta `Hoja` del ZIP original en `data/raw/Hoja`.

**No volver a correr el notebook 01 sobre `data/interim`:** sobrescribe los recortes que ya se
revisaron a mano. Las etiquetas finales son las carpetas de `data/interim/recortes`, corregidas
segun `docs/revision/INSTRUCCIONES_REVISION.txt`; el historial de git registra cada correccion.

Resultado de la revision manual: 131 de 2348 recortes cambiaron respecto a la sugerencia automatica
(129 de sana a lesion, 2 de lesion a sana). Clases finales: 1183 lesion (50.4 %) y 1165 sana (49.6 %).
