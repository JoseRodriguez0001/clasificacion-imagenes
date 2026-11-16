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
│   └── 02_construir_dataframe.ipynb   Etiquetas revisadas, balanceo, X/Y y division train/test
├── docs/
│   ├── proyecto/     Plan oficial y resumen del grupo
│   ├── profesor/     Notas de los videos y codigo de clase reconstruido (MLP y CNN)
│   └── revision/     Instrucciones y dudas del etiquetado manual
└── requirements.txt
```

En las siguientes etapas se agregan `models/` (modelos `.joblib` y `.keras`), `src/` (script de
inferencia para el profesor) y `reports/` (figuras, informe y presentacion).

## Instalacion

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

En VS Code, elegir el kernel `.venv` al abrir los notebooks. Los notebooks usan rutas relativas
a su propia carpeta (`../data/...`).

## Datos

Dataset: *Disease and pest in coffee leaves* (196 fotos de hojas con bicho mineiro). Para volver a
correr el notebook 01, copiar la carpeta `Hoja` del ZIP original en `data/raw/Hoja`.

**No volver a correr el notebook 01 sobre `data/interim`:** sobrescribe los recortes que ya se
revisaron a mano. Las etiquetas finales son las carpetas de `data/interim/recortes`, corregidas
segun `docs/revision/INSTRUCCIONES_REVISION.txt`; el historial de git registra cada correccion.
