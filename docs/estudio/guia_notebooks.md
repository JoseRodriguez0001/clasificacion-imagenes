# Guía del proyecto: qué hace cada notebook

Resumen paso a paso de todo el proyecto, notebook por notebook. Para cada uno: qué recibe, qué hace, qué entrega y qué decisiones hay que saber defender.

## Mapa general

```
196 fotos (data/raw/Hoja)
   │
   ▼  01  OpenCV: segmentar hoja, buscar manchas, medir    → 2348 recortes + 16 características
   │
   ▼  (revisión manual de los recortes en sus carpetas)    → 131 etiquetas corregidas
   │
   ▼  02  Tabla final: etiqueta, X, Y, One-Hot, división   → dataset_regiones.csv
   │
   ├─▶ 03  4 modelos clásicos (16 características)          → 4 archivos .joblib
   ├─▶ 04  MLP (16 características)                         → modelo_mlp.keras + escalador
   └─▶ 05  CNN (recortes de 64×64)                           → modelo_cnn.keras
          │
          ▼  06  Comparación de los 6 modelos               → tabla y figuras
          ▼  src/inferencia.py  Prueba del profesor          → clase de cada región en una foto nueva
```

| Paso     | Entra                                               | Sale                                                                                   |
| -------- | --------------------------------------------------- | -------------------------------------------------------------------------------------- |
| 01       | 196 fotos                                           | Recortes en `data/interim/recortes/{lesion,sana}` y `caracteristicas_regiones.csv` |
| 02       | CSV del 01 + carpetas revisadas                     | `data/processed/dataset_regiones.csv`                                                |
| 03       | `dataset_regiones.csv`                            | `models/modelo_{svm,knn,arbol,logistica}.joblib`, matrices y métricas               |
| 04       | `dataset_regiones.csv`                            | `models/modelo_mlp.keras`, `models/escalador_mlp.joblib`, curvas y pruebas         |
| 05       | `dataset_regiones.csv` + recortes                 | `models/modelo_cnn.keras`, curvas y pruebas                                          |
| 06       | Métricas de 03, 04 y 05                            | `reports/comparacion_modelos.csv` y 3 figuras                                        |
| `src/` | Una foto cualquiera + los 7 archivos de `models/` | Clase de cada región y figura con recuadros                                           |

---

## El problema de fondo

El dataset de Kaggle trae **196 fotos y todas son de hojas enfermas** (minador o *bicho mineiro*). El proyecto exige al menos 2 clases, así que no se puede clasificar "hoja sana / hoja enferma".

**Solución: clasificar regiones dentro de cada hoja.** Cada foto tiene zonas con lesión y zonas sanas, así que aporta ejemplos de las dos clases. Además, el sistema puede decir **dónde** está cada lesión, que es lo que pide el script del profesor.

---

## Notebook 01: extracción de regiones con OpenCV

**Objetivo:** convertir cada foto en varias regiones, cada una con un recorte de imagen y 16 números que la describen.

### Pasos

1. **Reducir la foto** de 4000×2250 a 1024 px de lado mayor (`cv2.resize` con `INTER_AREA`). Todo es unas 15 veces más rápido y las lesiones se siguen viendo.
2. **Separar la hoja del fondo** (`segmentar_hoja`):
   - pasa la foto al espacio de color **Lab** y la suaviza (desenfoque gaussiano) para quitar ruido;
   - toma el **color del fondo** de las orillas de la foto (mediana);
   - mide qué tan distinto del fondo es cada píxel y separa con el **umbral de Otsu**, que elige el corte automáticamente;
   - usa ese resultado como pistas para **GrabCut**, el algoritmo que refina la separación modelando los colores de la hoja y del fondo;
   - limpia con una **apertura morfológica** (borra manchitas y partes delgadas) y se queda con el **contorno más grande**, relleno: esa es la máscara de la hoja.
3. **Buscar el tejido no verde** (`mascara_no_verde`): píxeles con canal **a\* > 126** (de Lab: va de verde a rojo) **y saturación > 40** (descarta brillos blancos y fondo gris).
4. **Regiones candidatas** (`regiones_candidatas`): el tejido no verde **dentro de la hoja**, limpiado con apertura (quita puntos sueltos) y cierre (une pedazos de una misma lesión). Cada mancha de **al menos 150 px** es una región candidata.
5. **Recorte cuadrado** de cada región: el lado mayor de su rectángulo **+25 %** de margen (mínimo 48 px), centrado en la mancha. Si se sale de la foto, se rellena copiando el borde.
6. **16 características** de cada recorte (`caracteristicas`):
   - **forma (7):** tamaño del recorte, área, perímetro, circularidad, solidez, relación de aspecto y **proporción de mancha** (fracción del recorte que no es verde);
   - **color (7):** promedios de H, S y V (HSV), desviación de V, promedios de a\* y b\* (Lab) y desviación de a\*;
   - **textura (2):** contraste (desviación de los grises) y densidad de bordes (detector Canny).
7. **Etiqueta sugerida** con una regla simple: si la región es rojiza (a\* ≥ 130), grande (área ≥ 200) y con color (croma ≥ 12) → `lesion`; si no → `sana`. Cada recorte se guarda en **64×64** en la carpeta de su etiqueta (`_c00`, `_c01`…).
8. **Parches sanos:** en cada hoja se toman cuadrados de **tejido verde limpio** (al menos 90 % sobre la hoja y como máximo 1 % de mancha), tantos como lesiones sugeridas (mínimo 3). Se guardan en `sana` como `_s00`, `_s01`…
9. Se guarda la tabla `caracteristicas_regiones.csv`: **2348 regiones** (1289 candidatas y 1059 parches).

### Decisiones para defender

- **¿Por qué Lab?** Su canal a\* separa verde de rojo/café con un solo número; justo lo que distingue tejido sano de lesión.
- **¿Por qué las características se calculan sobre el recorte y no sobre la foto?** Para que se midan igual en entrenamiento, en los parches y en la foto nueva del profesor.
- **¿Por qué los parches tienen tamaños tomados de las candidatas?** Si todos midieran lo mismo, el modelo podría aprender "este tamaño = sana" sin mirar el color.
- **No se debe volver a correr:** sobrescribe los recortes que se revisaron a mano.

---

## Revisión manual (entre el 01 y el 02)

La regla automática se equivocaba: confundía sombras, bordes y brillos con lesiones, y dejaba pasar lesiones pálidas. Como **los modelos aprenden de las etiquetas**, el grupo revisó los **2348 recortes** a mano, moviendo cada uno a la carpeta correcta.

- **Criterio común: manda la región central del recorte**, que es la que detectó OpenCV y la que se encierra en el recuadro.
- **131 recortes corregidos** (129 de sana a lesión, 2 de lesión a sana).
- **48 dudosos** decididos en grupo y anotados en `docs/revision/DUDAS_REVISION.txt`.
- Ningún recorte se borró. **La carpeta donde quedó cada recorte es su etiqueta final.**

---

## Notebook 02: construir el DataFrame

**Objetivo:** armar la tabla final con X, Y, One-Hot y la división entre entrenamiento y prueba.

### Pasos

1. Lee `caracteristicas_regiones.csv`.
2. **Lee la etiqueta revisada desde las carpetas**: recorre `lesion` y `sana` y le asigna a cada archivo el nombre de la carpeta donde está.
3. Cuenta los **descartados (0)** y los **corregidos (131)**, con una tabla cruzada de sugerida frente a final.
4. **Balanceo de clases:** 1183 lesión (50,4 %) y 1165 sana (49,6 %). Está balanceado, así que no hace falta sobremuestreo ni pesos por clase.
5. **X** = las 16 características. **Y** de dos formas:
   - **`LabelEncoder`** → `y` = 0 (lesión) o 1 (sana), para scikit-learn;
   - **One-Hot** con `pd.get_dummies` → `Y_lesion`, `Y_sana` (por ejemplo, lesión = [1, 0]), para Keras.
6. **División por hoja** con `GroupShuffleSplit` (70 % / 30 %): **137 hojas para entrenar y 59 para probar**. Todos los recortes de una misma foto quedan del mismo lado.
7. Guarda `dataset_regiones.csv`: 2348 filas, 23 columnas (archivo, hoja, conjunto, 16 X, etiqueta, y, Y_lesion, Y_sana).
8. Histogramas de 4 características por clase para ver cuáles separan mejor.

### Decisiones para defender

- **¿Por qué dividir por hoja y no al azar?** Los recortes de una misma foto se parecen mucho (misma luz, misma hoja). Si unos quedan en entrenamiento y otros en prueba, el modelo "ya los conoce" y la nota sale inflada.
- **¿Por qué dos formatos de Y?** scikit-learn trabaja con enteros; el plan pide One-Hot y Keras lo usa con `categorical_crossentropy`.

| Conjunto      | Hojas | Lesión | Sana | Total |
| ------------- | ----- | ------- | ---- | ----- |
| Entrenamiento | 137   | 857     | 839  | 1696  |
| Prueba        | 59    | 326     | 326  | 652   |

---

## Notebook 03: modelos clásicos

**Objetivo:** entrenar 4 modelos de machine learning clásico con las 16 características, **cada uno por separado** (el plan prohíbe ensambles y votación; por eso no se usó Random Forest).

### Pasos

1. Carga el CSV y separa entrenamiento y prueba según la columna `conjunto`.
2. Prepara la **validación cruzada por hoja** con `GroupKFold` de 5 grupos: entrena con 4 grupos de hojas, valida con el quinto, y rota.
3. Para cada modelo, **`GridSearchCV`** prueba todas las combinaciones de hiperparámetros y elige la de mejor **F1 macro** en validación cruzada:

| Modelo                | Qué es                                                                                 | Hiperparámetros probados                             | Elegido                  |
| --------------------- | --------------------------------------------------------------------------------------- | ----------------------------------------------------- | ------------------------ |
| SVM (RBF)             | Busca la frontera con mayor margen entre clases; el kernel RBF permite fronteras curvas | C (castigo a errores) y gamma (alcance de cada punto) | C = 10, gamma = scale    |
| KNN                   | Clasifica según la clase de los k vecinos más cercanos                                | k y tipo de peso                                      | k = 5, uniforme          |
| Árbol de decisión   | Preguntas sucesivas sobre las variables                                                 | profundidad, mínimo por hoja, criterio               | entropía, profundidad 7 |
| Regresión logística | Modelo lineal que estima la probabilidad con la sigmoide                                | C (inverso de la regularización L2)                  | C = 10                   |

4. SVM, KNN y Logística van dentro de un **`Pipeline` con `StandardScaler`** (lleva cada variable a media 0 y desviación 1), porque dependen de la escala. El Árbol no lo necesita.
5. **Evaluación en el conjunto de prueba** (solo al final): reporte de clasificación, **matriz de confusión** y métricas.
6. Guarda cada modelo con **`joblib.dump`**.
7. **Prueba exigente:** evalúa solo las regiones candidatas (`_c`), sin los parches verdes.
8. Gráfica comparativa e **importancia de características según el Árbol**: `proporcion_mancha` 77 %, `desv_a` 11 %.

### Decisiones para defender

- **¿Por qué el escalador va dentro del Pipeline?** Así el escalador aprende solo de los datos de entrenamiento de cada partición y viaja junto al modelo cuando se guarda.
- **¿Por qué F1 macro?** Promedia el F1 de las dos clases sin favorecer a ninguna.
- **¿Por qué la validación cruzada también es por hoja?** Por la misma razón que la división del 02: evitar que el modelo valide con recortes de hojas que ya vio.

---

## Notebook 04: perceptrón multicapa (MLP)

**Objetivo:** una red neuronal densa con las **mismas 16 características**, partiendo del MLP de la clase (MNIST).

### Pasos

1. Carga los datos; **Y en One-Hot**.
2. **Validación aparte:** separa el 20 % de las **hojas de entrenamiento** (1356 regiones para entrenar y 340 para validar). La prueba queda intacta hasta el final.
3. **Normaliza con `StandardScaler`** (ajustado solo con entrenamiento) y lo guarda en `escalador_mlp.joblib`, porque el script de inferencia lo necesita.
4. **Arquitectura:**
   - entrada de 16;
   - Dense 64 → BatchNormalization → ReLU → Dropout 0,2 (con L2 de 0,001);
   - Dense 32 → BatchNormalization → ReLU → Dropout 0,2 (con L2);
   - salida Dense 2 con **softmax**.
   - Total: 3618 parámetros.
5. **4 pruebas de hiperparámetros, cambiando una sola cosa a la vez** (60 épocas cada una):

| Prueba          | Valores                  | Elegido | Por qué                                                                     |
| --------------- | ------------------------ | ------- | ---------------------------------------------------------------------------- |
| Learning rate   | 0,1 · 0,01 · 0,001     | 0,001   | 0,1 rinde peor; 0,01 y 0,001 empatan y 0,001 es el valor por defecto de Adam |
| Optimizador     | SGD · RMSprop · Adam   | Adam    | Mejor exactitud de validación                                               |
| Activación     | ReLU · tanh · sigmoide | ReLU    | Mejor exactitud de validación                                               |
| Regularización | sin · con               | con     | Sin ella, la exactitud de entrenamiento llega a 1,000: empieza a memorizar   |

6. **Modelo final:** Adam, `categorical_crossentropy`, lotes de 32, hasta 100 épocas con **EarlyStopping** (paciencia 10, recupera los mejores pesos). Paró en la **época 49**.
7. Curvas de entrenamiento, evaluación en prueba, predicciones con confianza, **matriz de confusión**, métricas y prueba exigente.
8. Guarda `modelo_mlp.keras` y prueba que se carga bien junto con el escalador.

### Decisiones para defender

- **¿Por qué `StandardScaler` y no dividir entre 255?** Dividir entre 255 sirve para píxeles. Aquí cada característica tiene su propia escala (un área de miles frente a una proporción entre 0 y 1).
- **¿Por qué `categorical_crossentropy` y no `sparse`?** Porque Y está en One-Hot; `sparse` es para etiquetas enteras.
- **¿Por qué lotes de 32 y no 512 como en clase?** Solo hay 1356 regiones para entrenar: con 512 habría 3 actualizaciones por época; con 32 hay 43.

---

## Notebook 05: red neuronal convolucional (CNN)

**Objetivo:** una red que aprende **directamente de la imagen** del recorte de 64×64, no de las 16 características. Parte de la CNN de las clases 7 y 8 (CIFAR-10).

### Pasos

1. Usa el CSV solo para saber la **etiqueta** y el **conjunto** de cada recorte. Lee los recortes de sus carpetas, los pasa de **BGR a RGB** y los divide entre **255**.
2. **Misma validación** que el MLP (las mismas hojas).
3. **Arquitectura:**
   - **Data Augmentation** como primera capa: volteo horizontal, rotación, zoom y borrado aleatorio. Solo actúa al entrenar; una lesión girada sigue siendo lesión;
   - **3 bloques convolucionales** de 32, 64 y 128 filtros 3×3: Conv2D → BatchNormalization → ReLU → MaxPool. El primero lleva **SpatialDropout2D 0,1** (apaga canales completos);
   - **GlobalAveragePooling** en vez de Flatten (muchos menos parámetros);
   - Dense 256 → BatchNormalization → Dropout 0,2;
   - salida Dense 2 con softmax.
   - Total: 128 706 parámetros.
4. **Pruebas** (30 épocas cada una):
   - **learning rate** 0,1 · 0,01 · 0,002 → se eligió **0,002** por tener la **menor pérdida de validación** (0,018);
   - **con o sin regularización:** la CNN sin Data Augmentation, BatchNormalization ni Dropout (la de la clase 6) sobreajusta: su pérdida de validación sube a 0,421, **23 veces más**.
5. **Modelo final:** Adam 0,002, lotes de 32, hasta 60 épocas con EarlyStopping. Paró en la **época 27**.
6. Curvas, evaluación, predicciones con imagen, **matriz de confusión**, métricas y prueba exigente.
7. Guarda `modelo_cnn.keras`.

### Decisiones para defender

- **¿Por qué la CNN gana?** El MLP solo ve 16 números que resumen la región; la CNN ve la imagen completa y aprende sus propios patrones de color y textura.
- **¿Por qué la exactitud de validación cae a 0,49 en las épocas 1 a 5?** BatchNormalization valida con promedios móviles que tardan varias épocas en ajustarse (momento 0,99 y solo 43 lotes por época). Mientras tanto la red asigna todo a una sola clase. Se estabiliza desde la época 13, y EarlyStopping recupera los mejores pesos.

---

## Notebook 06: comparación de los 6 modelos

**Objetivo:** poner lado a lado los 6 modelos. No entrena nada.

### Pasos

1. Une las métricas guardadas por los notebooks 03, 04 y 05 (todas sobre el **mismo conjunto de prueba**: 652 regiones de 59 hojas no vistas).
2. Agrega las métricas de la **prueba exigente** (solo candidatas). Estas cifras se copiaron a mano de las salidas de los notebooks; si se reentrena un modelo, hay que actualizarlas.
3. Ordena por F1 macro en candidatas y guarda `reports/comparacion_modelos.csv`.
4. Genera 3 figuras: comparación general, prueba completa frente a candidatas y las 6 matrices de confusión juntas.

### Resultados

| Puesto | Modelo     | Entrada             | Exactitud | F1 macro | F1 macro candidatas | Errores (de 652) |
| ------ | ---------- | ------------------- | --------- | -------- | ------------------- | ---------------- |
| 1      | CNN        | recorte 64×64      | 0,989     | 0,989    | **0,939**     | 7                |
| 2      | SVM        | 16 características | 0,983     | 0,983    | 0,912               | 11               |
| 3      | MLP        | 16 características | 0,980     | 0,980    | 0,897               | 13               |
| 4      | KNN        | 16 características | 0,979     | 0,979    | 0,890               | 14               |
| 5      | Árbol     | 16 características | 0,972     | 0,972    | 0,856               | 18               |
| 6      | Logística | 16 características | 0,966     | 0,966    | 0,850               | 22               |

### Cómo leer los resultados

- **La CNN es la mejor en todas las métricas.** Entre los que usan las 16 características, **el SVM supera al MLP**: con pocas variables tabulares, un modelo clásico bien ajustado compite con una red.
- **En todos los modelos el error más común es decir "sana" cuando era lesión**, sobre todo en lesiones pequeñas o pálidas. Es el error más costoso, porque se pasa por alto una lesión.
- **¿Los resultados son demasiado buenos?** En la prueba completa sí son altos, porque casi todas las regiones sanas son parches verdes, muy fáciles (solo con `proporcion_mancha < 0,05` se acierta el 94 %). La **prueba exigente**, solo con las 355 regiones que encontró OpenCV, es la más cercana al uso real: ahí el F1 baja a 0,85–0,94. Limitación: en esa prueba solo hay **29 regiones sanas**.

---

## `src/`: script de inferencia (prueba del profesor)

**Objetivo:** que el profesor cargue cualquier foto y vea la clase de cada región según cada modelo.

```bash
python src/inferencia.py ejemplos/bicho_mineiro203.jpg
```

### Pasos

1. **Valida la entrada:** que el archivo exista y que sea una imagen.
2. **Carga los 7 archivos de `models/`**: los 4 `.joblib`, el escalador, el MLP y la CNN.
3. **Procesa la foto con `src/procesamiento.py`**, que tiene **las mismas funciones del notebook 01**: segmenta la hoja, busca las candidatas y saca de cada una las 16 características y el recorte de 64×64.
4. **Clasifica cada región con los 6 modelos por separado**, sin votación:
   - clásicos: las 16 características tal cual (el escalador va dentro del Pipeline);
   - MLP: las 16 características pasadas por `escalador_mlp.joblib`;
   - CNN: el recorte en RGB dividido entre 255.
5. **Muestra el resultado:** en consola, la clase de cada región (y la confianza en MLP y CNN); en una figura, un panel por modelo con **rojo = lesión, verde = sana y azul = hoja detectada**. La figura se guarda en `reports/inferencia/`.

### Decisiones para defender

- **¿Cómo saben que procesa igual que en el entrenamiento?** Se comprobó con las 196 fotos: mismas 1289 regiones, mismas 16 características y mismos píxeles de los recortes.
- **Semilla fija de GrabCut** (`cv2.setRNGSeed(0)`): GrabCut tiene una parte aleatoria; con la semilla, la misma foto da siempre el mismo resultado.
- **El recorte de la CNN se pasa por JPG** porque los recortes de entrenamiento se guardaron en JPG.
- **Lectura con `np.fromfile` + `cv2.imdecode`** en lugar de `cv2.imread`, que en Windows no abre rutas con tildes (como `Imágenes`).
- **Limitaciones:** las fotos de entrenamiento son de una hoja sobre fondo claro; con fondos complejos la segmentación puede fallar. Solo conoce el minador, no otras enfermedades.

---

## Glosario rápido

| Término                               | Qué es                                                                                                            |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Máscara                               | Imagen en blanco y negro: blanco (255) = pertenece, negro (0) = no                                                 |
| Lab / a\*                              | Espacio de color; a\* va de verde (< 128) a rojo/café (> 128)                                                     |
| Otsu                                   | Método que elige automáticamente el umbral que separa dos grupos de intensidades                                 |
| GrabCut                                | Algoritmo que separa objeto y fondo modelando sus colores y cortando un grafo                                      |
| Apertura / cierre                      | Operaciones morfológicas: la apertura borra puntos sueltos; el cierre rellena huecos y une pedazos                |
| Contorno                               | Lista de puntos que recorre el borde de una zona blanca                                                            |
| One-Hot                                | Etiqueta como vector: lesión = [1, 0], sana = [0, 1]                                                              |
| `GroupShuffleSplit` / `GroupKFold` | Divisiones que respetan grupos (aquí, hojas): una hoja nunca queda en los dos lados                               |
| `GridSearchCV`                       | Prueba todas las combinaciones de hiperparámetros con validación cruzada                                         |
| `StandardScaler`                     | Lleva cada variable a media 0 y desviación 1                                                                      |
| `Pipeline`                           | Encadena escalador y modelo para que entrenen y se guarden juntos                                                  |
| Softmax                                | Convierte la salida de la red en probabilidades que suman 1                                                        |
| BatchNormalization                     | Normaliza la salida de una capa con la media y varianza del lote; estabiliza el entrenamiento                      |
| Dropout / SpatialDropout2D             | Apaga al azar neuronas (o canales completos) al entrenar, para no depender de unas pocas                           |
| L2                                     | Penaliza pesos grandes sumándolos a la pérdida                                                                   |
| Data Augmentation                      | Variaciones aleatorias de las imágenes de entrenamiento que no cambian la clase                                   |
| EarlyStopping                          | Detiene el entrenamiento cuando la pérdida de validación deja de mejorar y recupera los mejores pesos            |
| Precisión / Recall / F1               | De lo marcado como lesión, cuánto lo era / de las lesiones reales, cuántas encontró / media armónica de ambas |
| F1 macro                               | Promedio del F1 de las dos clases, sin favorecer a ninguna                                                         |
