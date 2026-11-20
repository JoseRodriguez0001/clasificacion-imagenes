# Explicación del notebook 01: extracción de regiones con OpenCV

Explicación línea por línea de `notebooks/01_extraccion_regiones.ipynb`: qué hace cada instrucción, qué concepto hay detrás y por qué se hizo así. Sirve para preparar la defensa.

## Contenido

- [Conceptos base](#conceptos-base)
- [Celda 0: encabezado](#celda-0-encabezado)
- [Celda 2: librerías](#celda-2-librerías)
- [Celda 4: rutas y parámetros](#celda-4-rutas-y-parámetros)
- [Celda 6: lista de fotos](#celda-6-lista-de-fotos)
- [Celda 8: `cargar_imagen`](#celda-8-cargar_imagen)
- [Celda 10: `segmentar_hoja`](#celda-10-segmentar_hoja)
- [Celda 12: `mascara_no_verde`](#celda-12-mascara_no_verde)
- [Celda 14: `regiones_candidatas`](#celda-14-regiones_candidatas)
- [Celda 16: recortes cuadrados](#celda-16-recortes-cuadrados)
- [Celda 18: `caracteristicas`, las 16 variables](#celda-18-caracteristicas-las-16-variables)
- [Celda 20: probar con una imagen](#celda-20-probar-con-una-imagen)
- [Celda 22: procesar todo el dataset](#celda-22-procesar-todo-el-dataset)
- [Celda 24: guardar la tabla](#celda-24-guardar-la-tabla)
- [Celda 26: resumen de la sugerencia](#celda-26-resumen-de-la-sugerencia)
- [Celda 28: muestra visual de recortes](#celda-28-muestra-visual-de-recortes)
- [El flujo completo en una línea](#el-flujo-completo-en-una-línea)

---

## Conceptos base

Estos 5 conceptos se usan en todo el notebook.

**1. Una imagen es una tabla de números (un arreglo de NumPy).**
`cv2.imread` devuelve un arreglo de forma `(alto, ancho, 3)`. Cada píxel tiene 3 números entre 0 y 255, uno por canal de color. El tipo es `uint8`: entero sin signo de 8 bits, que solo admite valores de 0 a 255.

**2. OpenCV usa el orden BGR, no RGB.**
El primer canal es azul, el segundo verde y el tercero rojo. Matplotlib espera RGB; por eso, antes de mostrar una imagen con `plt.imshow`, se convierte con `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`. Si no, las hojas se verían azules.

**3. En un arreglo se indexa primero la fila (y) y luego la columna (x).**
`img[y0:y1, x0:x1]` toma un rectángulo de la imagen. Las funciones de OpenCV, en cambio, reciben puntos como `(x, y)`. Esta diferencia de orden es la fuente de error más común.

**4. Una máscara es una imagen en blanco y negro.**
Solo tiene dos valores: 255 (blanco, "sí pertenece") y 0 (negro, "no pertenece"). Por ejemplo, la máscara de la hoja es blanca donde hay hoja y negra donde hay fondo.

**5. Espacios de color.** La misma foto se puede describir con otros 3 números por píxel:

- **HSV**: H = tono (qué color es; en OpenCV va de 0 a 179), S = saturación (qué tan intenso es; 0 a 255) y V = brillo (0 a 255).
- **Lab**: L = luminosidad, **a\* = eje verde ↔ rojo** y b\* = eje azul ↔ amarillo. En OpenCV, los canales a y b se guardan **desplazados en 128**:

  - **128 = neutro** (gris);
  - **menos de 128 = verde**;
  - **más de 128 = rojo o café**.

  Por eso Lab es ideal aquí: con un solo número (a\*) se separa la hoja verde de la lesión café.

---

## Celda 0: encabezado

```python
"""
Curso: Inteligencia Artificial - IA
...
Clases: "lesion" (region enferma) y "sana" (tejido sano)
"""
```

- Es un texto entre comillas triples (un *docstring*). Python no lo ejecuta como instrucción; solo documenta el archivo: curso, integrantes, dataset y clases.
- Como es la última expresión de la celda, Jupyter lo muestra como salida. Por eso aparece impreso al correr el notebook.

---

## Celda 2: librerías

```python
import os            # rutas de archivos y creacion de carpetas
import glob          # buscar archivos con patrones como "*.jpg"
import random        # azar de Python (random.choice)
import numpy as np   # arreglos numericos: las imagenes son arreglos de NumPy
import pandas as pd  # tablas (DataFrame) y guardar CSV
import cv2           # OpenCV: todo el procesamiento de imagenes
import matplotlib.pyplot as plt  # graficas y mostrar imagenes
```

- `import X as Y` le pone un nombre corto a la librería: `np`, `pd` y `plt` son convenciones universales.
- `cv2` es el nombre con el que se importa OpenCV en Python, por razones históricas: así se llamaba su segunda versión de la interfaz de Python.

### La librería `glob`

`glob` viene incluida en Python (no hay que instalarla). Sirve para **buscar archivos cuyo nombre sigue un patrón**, usando comodines:

| Comodín  | Significa                           | Ejemplo          | Encuentra                                             |
| --------- | ----------------------------------- | ---------------- | ----------------------------------------------------- |
| `*`     | cualquier texto, de cualquier largo | `*.jpg`        | todos los archivos que terminan en `.jpg`           |
| `?`     | exactamente un carácter            | `foto?.jpg`    | `foto1.jpg` o `fotoA.jpg`, pero no `foto10.jpg` |
| `[...]` | uno de los caracteres de la lista   | `foto[12].jpg` | `foto1.jpg` y `foto2.jpg`                         |

Devuelve una **lista con las rutas** de los archivos que coinciden. Se parece a `os.listdir(carpeta)`, pero `os.listdir` devuelve **todos** los archivos y solo el nombre, mientras que `glob` **filtra con el patrón** y devuelve la ruta completa.

---

## Celda 4: rutas y parámetros

```python
RUTA_DATASET = os.path.join("..", "data", "raw", "Hoja")
```

- `os.path.join` une las partes de una ruta con el separador correcto del sistema operativo: `\` en Windows y `/` en Linux o Mac. Resultado: `..\data\raw\Hoja`.
- `".."` significa "la carpeta de arriba". El notebook está en `notebooks/`; al subir un nivel queda en la raíz del proyecto, y desde ahí entra a `data/raw/Hoja`.

```python
RUTA_INTERIM = os.path.join("..", "data", "interim")
RUTA_RECORTES = os.path.join(RUTA_INTERIM, "recortes")
RUTA_LESION = os.path.join(RUTA_RECORTES, "lesion")
RUTA_SANA = os.path.join(RUTA_RECORTES, "sana")
os.makedirs(RUTA_LESION, exist_ok=True)
os.makedirs(RUTA_SANA, exist_ok=True)
```

- Arma las rutas de salida y crea las carpetas `lesion` y `sana`.
- `os.makedirs` crea también las carpetas intermedias que falten.
- `exist_ok=True` evita un error si la carpeta ya existe.

```python
LADO_MAX = 1024        # lado mayor de trabajo en pixeles
TAM_RECORTE = 64       # tamano final de cada recorte
AREA_MINIMA = 150      # area minima de una region candidata
UMBRAL_A = 126         # canal a* de Lab: por encima ya no es verde
UMBRAL_S = 40          # saturacion minima para no tomar brillos ni fondo
```

Son **constantes**; se escriben en mayúsculas por convención. Juntarlas arriba permite ajustar el método sin buscar números escondidos en el código.

| Constante       | Valor | Para qué sirve                                                                                                                                                               |
| --------------- | ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `LADO_MAX`    | 1024  | Las fotos miden 4000×2250. Reducirlas hace todo **unas 15 veces más rápido**, y 1024 px de lado basta para ver las lesiones.                                         |
| `TAM_RECORTE` | 64    | Tamaño fijo de cada recorte, porque la CNN necesita que todas sus entradas midan lo mismo.                                                                                   |
| `AREA_MINIMA` | 150   | Descarta manchas diminutas, que suelen ser ruido o puntos de brillo.                                                                                                          |
| `UMBRAL_A`    | 126   | Si el canal a\* es mayor que 126, el píxel "ya no es verde". Se usa 126 y no 128 para atrapar también lesiones pálidas o amarillentas, que quedan casi en el punto neutro. |
| `UMBRAL_S`    | 40    | Exige un mínimo de saturación. Los brillos blancos y el fondo gris tienen saturación baja y así no se confunden con manchas.                                              |

```python
random.seed(1)
np.random.seed(1)
```

- Fijan la **semilla** del azar: el punto de partida de los números aleatorios.
- Con la misma semilla, el azar sale igual en cada ejecución. Aquí sirve para que los parches sanos, que se eligen al azar en la celda 22, salgan siempre en las mismas posiciones.
- Hay dos semillas porque el código usa dos generadores distintos: el de Python (`random.choice`) y el de NumPy (`np.random.randint`).

---

## Celda 6: lista de fotos

```python
archivos = sorted(glob.glob(os.path.join(RUTA_DATASET, "*.jpg")))
print("Imagenes encontradas: ", len(archivos))
```

1. `os.path.join(RUTA_DATASET, "*.jpg")` arma el patrón `../data/raw/Hoja/*.jpg`.
2. `glob.glob(...)` devuelve todas las fotos `.jpg` de esa carpeta, por ejemplo `['../data/raw/Hoja/bicho_mineiro2.jpg', '../data/raw/Hoja/bicho_mineiro15.jpg', ...]`.
3. `sorted(...)` las ordena, porque `glob` no garantiza un orden fijo; depende del sistema operativo.
4. `len(archivos)` cuenta cuántas son: 196.

Por qué importa el `sorted`:

- **El orden es alfabético, no numérico.** Por eso `bicho_mineiro10` va antes que `bicho_mineiro2`: se compara letra por letra, y "1" va antes que "2". Al proyecto no le afecta, porque cada recorte guarda el nombre de su hoja.
- **El orden tiene que ser siempre el mismo.** GrabCut tiene una parte aleatoria que depende de cuántas fotos se procesaron antes (ver celda 10). Sin `sorted`, en otro computador las fotos podrían procesarse en otro orden y salir regiones ligeramente distintas.

---

## Celda 8: `cargar_imagen`

```python
def cargar_imagen(ruta):
```

- `def` define una **función**: un bloque de código con nombre que se puede reutilizar. Recibe `ruta`, la ubicación de la foto.

```python
    img = cv2.imread(ruta)
```

- Lee el archivo y lo convierte en un arreglo `(2250, 4000, 3)` en formato BGR.

```python
    alto, ancho = img.shape[:2]
```

- `img.shape` es `(alto, ancho, canales)`.
- `[:2]` toma solo los dos primeros valores. Esto se llama *slicing* (rebanado).
- Se reparten en dos variables a la vez; esto se llama *desempaquetado*.

```python
    escala = LADO_MAX / max(alto, ancho)
```

- Calcula cuánto hay que reducir: 1024 / 4000 = 0.256.
- Usa el **lado mayor** para que funcione igual con fotos horizontales y verticales.

```python
    img = cv2.resize(img, (int(ancho * escala), int(alto * escala)),
                     interpolation=cv2.INTER_AREA)
```

- Redimensiona a unos 1024×576.
- Ojo: `cv2.resize` recibe el tamaño como **(ancho, alto)**, es decir (x, y). `int()` convierte a entero, porque no existen fracciones de píxel.
- `INTER_AREA` es el método recomendado para **reducir** imágenes: cada píxel nuevo es el promedio de los píxeles originales que cubre. Así no aparecen dientes de sierra ni se pierden detalles finos de forma brusca.

```python
    return img, escala
```

- Devuelve la imagen reducida y la escala usada. La escala se guarda en el CSV para poder convertir coordenadas a la foto original si alguna vez se necesita.

---

## Celda 10: `segmentar_hoja`

Es la función más compleja. **Objetivo:** obtener una máscara blanca exactamente donde está la hoja. Lo hace en 4 etapas:

1. adivinar el color del fondo;
2. hacer una primera separación con Otsu;
3. darle "pistas" (semillas) a GrabCut;
4. dejar que GrabCut refine y limpiar el resultado.

### Etapa 1: pasar a Lab y suavizar

```python
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
```

- Convierte de BGR a Lab.
- `.astype(np.float32)` cambia el tipo a decimal. Con `uint8`, una resta como 5 − 10 no da −5 sino 251, porque el valor "da la vuelta" (*overflow*). En decimal las cuentas salen bien.

```python
    lab = cv2.GaussianBlur(lab, (7, 7), 0)
```

- **Desenfoque gaussiano:** cada píxel se reemplaza por un promedio ponderado de sus vecinos en una ventana de 7×7, donde los más cercanos pesan más (forma de campana de Gauss).
- Sirve para quitar el **ruido**: píxeles sueltos de color raro que ensuciarían la segmentación.
- El `0` le dice a OpenCV que calcule la intensidad del desenfoque a partir del tamaño de la ventana.

### Etapa 2: color del fondo

```python
    borde = np.concatenate([lab[:15].reshape(-1, 3), lab[-15:].reshape(-1, 3),
                            lab[:, :15].reshape(-1, 3), lab[:, -15:].reshape(-1, 3)])
```

La idea es que **la hoja está en el centro, así que el borde de la foto es fondo**. Esta línea toma 4 franjas:

- `lab[:15]`: las primeras 15 filas, la franja de arriba;
- `lab[-15:]`: las últimas 15 filas, la de abajo;
- `lab[:, :15]`: todas las filas y las primeras 15 columnas, la de la izquierda;
- `lab[:, -15:]`: la de la derecha.

Después:

- `.reshape(-1, 3)` aplana cada franja en una lista de píxeles con 3 valores (L, a, b). El `-1` le pide a NumPy que calcule solo cuántas filas salen.
- `np.concatenate` une las 4 listas en una sola.

```python
    fondo = np.median(borde, axis=0)
```

- La **mediana** de cada canal (`axis=0` = por columna) da el color típico del fondo: 3 números (L, a, b).
- Se usa mediana y no promedio porque es **robusta**: si la punta de la hoja toca el borde de la foto, esos pocos píxeles verdes no mueven la mediana. El promedio sí se desviaría.

### Etapa 3: qué tan distinto del fondo es cada píxel

```python
    distancia = np.sqrt(((lab - fondo) ** 2).sum(axis=2))
```

- Es la **distancia euclidiana** en el espacio Lab entre cada píxel y el color del fondo: √(ΔL² + Δa² + Δb²). Es la misma fórmula de distancia entre dos puntos, pero en 3 dimensiones de color.
- `lab - fondo` resta el color del fondo a **todos** los píxeles a la vez. NumPy repite el vector `fondo` automáticamente; esto se llama *broadcasting*.
- `.sum(axis=2)` suma los 3 canales de cada píxel.
- Resultado: una imagen en la que cada valor indica qué tan distinto del fondo es ese píxel. Alto = probablemente hoja.

```python
    croma = np.sqrt((lab[..., 1] - 128) ** 2 + (lab[..., 2] - 128) ** 2)
```

- El **croma** es qué tan "colorido" es un píxel: su distancia al gris neutro (a = 128, b = 128).
- `lab[..., 1]` significa "todas las filas, todas las columnas, canal 1" (el canal a\*). Los `...` (*Ellipsis*) abrevian "todas las dimensiones anteriores".
- El fondo blanco o gris tiene croma casi 0; la hoja verde tiene croma alto. Se usa en la etapa 4.

```python
    dist8 = np.clip(distancia * 2, 0, 255).astype(np.uint8)
```

- Otsu necesita una imagen de 8 bits (0 a 255), así que hay que convertir.
- `* 2` estira el contraste, porque las distancias suelen ser pequeñas.
- `np.clip(..., 0, 255)` recorta: lo que pase de 255 queda en 255.

```python
    umbral, _ = cv2.threshold(dist8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
```

- **Umbralización:** convierte una imagen de grises en blanco y negro según un número límite.
- **Método de Otsu:** elige ese límite **automáticamente**. Mira el histograma (cuántos píxeles hay de cada valor) y busca el corte que mejor separa dos grupos, el fondo y la hoja. Técnicamente, maximiza la varianza entre los dos grupos.
- El `0` que se pasa como umbral se ignora, porque Otsu calcula el suyo.
- La función devuelve el umbral y la imagen binaria. La imagen no se usa, por eso va a `_`, que es la convención para "esto lo descarto".

```python
    probable = (dist8 > umbral).astype(np.uint8)
```

- Píxeles más lejos del fondo que el umbral = "probablemente hoja".
- La comparación da `True`/`False`, y `.astype(np.uint8)` lo convierte en 1/0.

### Etapa 4: semillas para GrabCut

**¿Qué es GrabCut?** Es un algoritmo de OpenCV (Rother y otros, 2004) que separa un objeto del fondo:

1. Modela los colores del objeto y los del fondo con **mezclas de gaussianas** (GMM): varias "nubes" de color, 5 por cada lado.
2. Arma un **grafo**: cada píxel es un nodo, conectado con sus vecinos y con dos nodos especiales, "objeto" y "fondo".
3. Busca el **corte mínimo** del grafo: la forma más "barata" de separar objeto y fondo. Eso equilibra dos cosas: que cada píxel quede con el grupo cuyo color se le parece más, y que el borde sea suave, sin cortar entre vecinos de color parecido.
4. Repite: con la separación nueva actualiza las nubes de color y vuelve a cortar.

GrabCut necesita que le den **pistas iniciales**. Para eso se usa la matriz `marca`, con 4 valores posibles:

| Constante     | Valor | Significado                                          |
| ------------- | ----- | ---------------------------------------------------- |
| `GC_BGD`    | 0     | fondo **seguro** (GrabCut no lo puede cambiar) |
| `GC_FGD`    | 1     | objeto **seguro** (no lo puede cambiar)        |
| `GC_PR_BGD` | 2     | **probablemente** fondo (GrabCut decide)       |
| `GC_PR_FGD` | 3     | **probablemente** objeto (GrabCut decide)      |

```python
    seguro = cv2.erode(probable, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
```

- **Erosión:** "come" los bordes de la zona blanca. Un píxel queda blanco solo si **toda** la elipse de 41×41 a su alrededor es blanca.
- `getStructuringElement` crea esa forma, la "brocha" de la operación (*elemento estructurante*). Aquí es una elipse de 41×41.
- Resultado: el centro de la hoja, unos 20 px hacia adentro del borde. Ahí **seguro** es hoja.

```python
    marca = np.full(img.shape[:2], cv2.GC_PR_BGD, np.uint8)
```

- Crea la matriz de pistas del tamaño de la imagen, toda llena con "probablemente fondo".

```python
    marca[probable > 0] = cv2.GC_PR_FGD
```

- **Indexación booleana:** `probable > 0` es una matriz de `True`/`False`. La asignación cambia **solo** los píxeles en `True`, que pasan a "probablemente hoja".

```python
    marca[(croma < 7) & (lab[..., 0] > fondo[0] - 25)] = cv2.GC_BGD
```

- Píxeles **sin color** (croma < 7, es decir, gris o blanco) **y** tan claros como el fondo (L mayor que la luminosidad del fondo menos 25) pasan a fondo **seguro**.
- `&` es el "y" lógico entre matrices; cada condición va entre paréntesis.
- Sirve para que las sombras claras y el papel no se cuelen como hoja.

```python
    marca[seguro > 0] = cv2.GC_FGD
```

- El centro de la hoja pasa a objeto **seguro**.
- **El orden importa:** cada asignación sobrescribe a la anterior. Esta va después de la del croma, así que una mancha blanquecina en el centro de la hoja sigue contando como hoja.

```python
    marco = np.zeros(img.shape[:2], bool)
    marco[:8] = True
    marco[-8:] = True
    marco[:, :8] = True
    marco[:, -8:] = True
```

- Crea un **marco** de 8 px alrededor de toda la foto, con `True` en las 4 orillas.

```python
    marca[marco & (probable == 0)] = cv2.GC_BGD
    marca[marco & (croma < 12)] = cv2.GC_BGD
```

- En la orilla de la foto, lo que Otsu no marcó como hoja, o lo que tiene poco color, es fondo **seguro**.
- Le da a GrabCut ejemplos claros del fondo.

### Etapa 5: ejecutar GrabCut

```python
    modelo_fondo = np.zeros((1, 65), np.float64)
    modelo_hoja = np.zeros((1, 65), np.float64)
```

- Son los espacios donde GrabCut guarda sus "nubes de color".
- ¿Por qué 65? Son 5 gaussianas × 13 números: 1 peso + 3 valores de la media (B, G, R) + 9 de la covarianza (una matriz de 3×3). OpenCV exige este tamaño exacto.

```python
    cv2.grabCut(img, marca, None, modelo_fondo, modelo_hoja, 4, cv2.GC_INIT_WITH_MASK)
```

- `img`: la foto en color.
- `marca`: las pistas. **GrabCut la modifica directamente** con el resultado (en el mismo lugar, *in place*), por eso la función no devuelve nada que se guarde.
- `None`: no se usa un rectángulo inicial, porque las pistas ya vienen en la máscara.
- `4`: número de iteraciones (ciclos de refinar).
- `GC_INIT_WITH_MASK`: le indica que arranque desde la máscara de pistas.
- ⚠️ Internamente usa **k-means con números aleatorios** para crear las nubes de color. Por eso la misma foto puede segmentarse un poco distinto según cuántas fotos se procesaron antes, y por eso el script de inferencia fija la semilla con `cv2.setRNGSeed(0)`.

```python
    mascara = np.where((marca == cv2.GC_FGD) | (marca == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
```

- `np.where(condición, A, B)` pone A donde la condición se cumple y B donde no.
- `|` es el "o" lógico.
- Resultado: 255 en todo lo que GrabCut decidió que es hoja, seguro o probable.

```python
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
```

- **Apertura** (*opening*) = erosión seguida de dilatación.
  - La erosión hace desaparecer lo que es más pequeño o más delgado que la brocha.
  - La dilatación devuelve su tamaño a lo que sobrevivió.
- Efecto: borra manchitas sueltas y partes muy delgadas, como trozos de sombra o un pecíolo fino, sin cambiar la forma de la hoja.

### Etapa 6: quedarse solo con la hoja

```python
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
```

- **Contorno** = la lista de puntos (x, y) que recorre el borde de una zona blanca.
- `RETR_EXTERNAL`: solo los contornos **exteriores**; ignora los agujeros de adentro.
- `CHAIN_APPROX_SIMPLE`: guarda solo las esquinas de los tramos rectos, no todos los puntos. Ahorra memoria.
- Devuelve los contornos y una "jerarquía" (qué contorno está dentro de cuál), que aquí no se usa (`_`).

```python
    contorno = max(contornos, key=cv2.contourArea)
```

- Elige el contorno de **mayor área**: la hoja. Descarta pedazos sueltos que hayan quedado.
- `key=cv2.contourArea` le dice a `max` que compare por área.
- Si no hay ningún contorno, falla con `ValueError`. Por eso el script de inferencia captura ese error y responde "no se encontró una hoja".

```python
    hoja = np.zeros_like(mascara)
    cv2.drawContours(hoja, [contorno], -1, 255, -1)
    return hoja, contorno
```

- `zeros_like` crea una imagen negra del mismo tamaño.
- `drawContours` dibuja el contorno de la hoja:
  - `[contorno]` va en lista porque la función acepta varios;
  - el primer `-1` = dibujar todos los de la lista;
  - `255` = color blanco;
  - el último `-1` = grosor negativo, que significa **relleno**.
- **¿Por qué rellenar?** Si GrabCut dejó un hueco dentro de la hoja (por ejemplo, una lesión muy oscura que confundió con fondo), el relleno lo tapa. Así **las lesiones del interior quedan dentro de la máscara** y se pueden detectar después.
- Devuelve la máscara rellena y el contorno, que se usa para dibujar el borde azul.

---

## Celda 12: `mascara_no_verde`

```python
def mascara_no_verde(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
```

- Convierte a los dos espacios de color: HSV para la saturación y Lab para el canal a\*.

```python
    canal_a = cv2.GaussianBlur(lab[..., 1], (5, 5), 0)
```

- Toma el canal a\* (índice 1) y lo suaviza con una ventana de 5×5 para quitar el ruido.

```python
    mascara = ((canal_a > UMBRAL_A) & (hsv[..., 1] > UMBRAL_S)).astype(np.uint8) * 255
    return mascara
```

Un píxel es "no verde" si cumple **las dos condiciones**:

1. `canal_a > 126`: va hacia el rojo o café, no hacia el verde;
2. `S > 40`: tiene color de verdad. Así se descartan los brillos blancos y el fondo gris, que pueden tener un a\* cercano a 128 pero casi nada de saturación.

`.astype(np.uint8) * 255` convierte `True`/`False` en 255/0, es decir, en una máscara.

**Esta función se usa dos veces:** sobre la foto completa (para encontrar regiones) y sobre cada recorte (para medir la mancha).

---

## Celda 14: `regiones_candidatas`

```python
def regiones_candidatas(img, hoja):
    mascara = cv2.bitwise_and(mascara_no_verde(img), hoja)
```

- `bitwise_and` es un "Y" píxel por píxel: queda blanco solo lo que es blanco **en las dos** máscaras.
- Resultado: **tejido no verde que está dentro de la hoja**. Se elimina el fondo, aunque tenga algo de color.

```python
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
```

- **Apertura** de 5×5: borra puntitos sueltos de pocos píxeles.

```python
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
```

- **Cierre** (*closing*) = dilatación seguida de erosión. Es lo contrario de la apertura.
- Efecto: **rellena huecos pequeños y une pedazos cercanos**. Una lesión del minador suele tener partes de distinto color; el cierre las une en una sola región en vez de varias.

```python
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos = [c for c in contornos if cv2.contourArea(c) >= AREA_MINIMA]
    return contornos, mascara
```

- Encuentra el contorno de cada mancha.
- La segunda línea es una **comprensión de lista** (*list comprehension*): "dame cada `c` de `contornos` cuya área sea de al menos 150 px". Es una forma corta de escribir un `for` con un `if`.
- Cada contorno que sobrevive es una **región candidata**.

---

## Celda 16: recortes cuadrados

### `caja_cuadrada` (se usa primero)

```python
def caja_cuadrada(contorno):
    x, y, w, h = cv2.boundingRect(contorno)
```

- `boundingRect` devuelve el **rectángulo más pequeño, alineado con los ejes, que encierra el contorno**: esquina superior izquierda (x, y), ancho w y alto h. Es el recuadro que se dibuja en la inferencia.

```python
    lado = int(max(w, h) * 1.25)
    lado = max(lado, 48)
```

- Toma el lado mayor del rectángulo y lo agranda un **25 %**, para dejar **contexto** alrededor de la mancha. Así el modelo ve la mancha y algo del tejido que la rodea.
- Mínimo 48 px: si la mancha es diminuta, el recorte igual tiene un tamaño razonable.

```python
    return x + w / 2, y + h / 2, lado
```

- Devuelve el **centro** del rectángulo y el lado del cuadrado.

### `recortar`

```python
def recortar(img, cx, cy, lado):
    mitad = lado // 2
```

- `//` es la **división entera**: 75 // 2 = 37, sin decimales.

```python
    borde = cv2.copyMakeBorder(img, mitad, mitad, mitad, mitad, cv2.BORDER_REPLICATE)
```

- **Problema:** si la mancha está cerca del borde de la foto, el cuadrado se saldría de la imagen.
- **Solución:** agrandar la imagen agregando `mitad` píxeles en los 4 lados.
- `BORDER_REPLICATE` rellena esa franja **copiando el último píxel de cada orilla**, como si se estirara el borde. Es mejor que rellenar con negro, que inventaría una "mancha oscura" falsa.

```python
    x0 = int(cx)
    y0 = int(cy)
    recorte = borde[y0:y0 + 2 * mitad, x0:x0 + 2 * mitad]
    return recorte
```

- **El truco:** después de agregar `mitad` píxeles arriba y a la izquierda, el punto (cx, cy) de la foto original queda en (cx + mitad, cy + mitad) de la imagen agrandada.
- Por eso, tomar desde `cy` hasta `cy + 2·mitad` en la imagen agrandada equivale a tomar desde `cy − mitad` hasta `cy + mitad` en la original: **un cuadrado centrado en la mancha**.
- Recuerda que el corte es `[filas (y), columnas (x)]`.

---

## Celda 18: `caracteristicas`, las 16 variables

```python
NOMBRES_X = ["lado_px", "area_mancha", ..., "densidad_bordes"]
```

- Es la lista con los nombres y el **orden** de las 16 columnas de X. Los modelos guardados esperan exactamente este orden.

```python
def caracteristicas(recorte, lado):
    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(recorte, cv2.COLOR_BGR2LAB)
    gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
```

- Prepara 3 versiones del recorte: HSV, Lab y escala de grises (un solo canal de brillo).
- **Todo se calcula sobre el recorte**, no sobre la foto completa. Así se mide igual una región candidata, un parche sano o una región de una foto nueva del profesor.

### Forma (7 características)

```python
    mancha = mascara_no_verde(recorte)
    contornos, _ = cv2.findContours(mancha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = perimetro = circularidad = solidez = aspecto = 0.0
```

- Vuelve a buscar el tejido no verde, ahora **dentro del recorte**.
- Pone todas las medidas en 0 por defecto. Si el recorte no tiene mancha, como un parche verde, las medidas de forma quedan en 0. Eso es información útil para el modelo.

```python
    if len(contornos) > 0:
        c = max(contornos, key=cv2.contourArea)
```

- Si hay manchas, toma la **más grande**.

```python
        area = cv2.contourArea(c)
        perimetro = cv2.arcLength(c, True)
```

- `contourArea`: área encerrada, en píxeles.
- `arcLength`: largo del borde. `True` indica que el contorno es **cerrado**, que el último punto se une con el primero.

```python
        if perimetro > 0:
            circularidad = 4 * np.pi * area / (perimetro ** 2)
```

- **Circularidad** = 4π·área / perímetro².
  - Vale **1 para un círculo perfecto**, porque el círculo es la figura con más área para su perímetro.
  - Baja para formas alargadas o con bordes irregulares.
- El `if` evita dividir entre cero.

```python
        area_casco = cv2.contourArea(cv2.convexHull(c))
        if area_casco > 0:
            solidez = area / area_casco
```

- **Envolvente convexa** (`convexHull`): el polígono más pequeño sin entrantes que encierra la mancha. Es como estirar una liga elástica alrededor de ella.
- **Solidez** = área de la mancha / área de la envolvente.
  - Cerca de 1: mancha compacta.
  - Baja: mancha con entrantes o ramificada, como las **galerías serpenteantes del minador**.

```python
        _, _, w, h = cv2.boundingRect(c)
        aspecto = w / h
```

- **Relación de aspecto** = ancho / alto del rectángulo de la mancha. Mayor que 1 es horizontal; menor que 1, vertical.
- `_, _,` descarta x e y, que no se necesitan.

```python
    proporcion = (mancha > 0).mean()
```

- `(mancha > 0)` da `True`/`False` por píxel, y el **promedio** de valores `True`/`False` es la **proporción** de `True` (`True` cuenta como 1).
- Resultado: **qué fracción del recorte no es verde**.
- Es la **característica más importante**: el Árbol le da el 77 % de su importancia.

### Color y textura

```python
    bordes = cv2.Canny(gris, 50, 150)
```

- **Detector de bordes de Canny:** marca los píxeles donde el brillo cambia bruscamente.
- Usa **dos umbrales** (histéresis):
  - un cambio mayor que 150 es borde seguro;
  - entre 50 y 150 es borde solo si está conectado a un borde seguro;
  - menos de 50 no es borde.
- Así se mantienen los bordes continuos y se ignora el ruido.

```python
    fila = {
        "lado_px": lado,
        ...
        "media_h": hsv[..., 0].mean(),
        "media_s": hsv[..., 1].mean(),
        "media_v": hsv[..., 2].mean(),
        "desv_v": hsv[..., 2].std(),
        "media_a": lab[..., 1].mean(),
        "media_b": lab[..., 2].mean(),
        "desv_a": lab[..., 1].std(),
        "contraste": gris.std(),
        "densidad_bordes": (bordes > 0).mean(),
    }
    return fila
```

- Arma un **diccionario** (pares nombre: valor), que será una fila de la tabla.
- `.mean()` es el promedio de un canal en todo el recorte, y `.std()` es la **desviación estándar**: qué tan variado es.

| Característica                         | Qué mide                                                                                                                                                |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lado_px`                             | Tamaño del recorte en la imagen de 1024 px, es decir, qué tan grande es la región                                                                     |
| `media_h` / `media_s` / `media_v` | Tono, saturación y brillo promedio                                                                                                                      |
| `desv_v`                              | Variación del brillo: un recorte con sombras o manchas oscuras varía más                                                                              |
| `media_a` / `media_b`               | Promedio de verde↔rojo y de azul↔amarillo                                                                                                              |
| `desv_a`                              | Variación del canal a\*. Alta = **mezcla de verde y café**, típico de un recorte con lesión. Es la 2.ª característica más importante (11 %) |
| `contraste`                           | Desviación estándar de los grises                                                                                                                      |
| `densidad_bordes`                     | Fracción de píxeles que son borde: mide la textura                                                                                                     |

---

## Celda 20: probar con una imagen

```python
indice = 0
img, escala = cargar_imagen(archivos[indice])
hoja, contorno_hoja = segmentar_hoja(img)
contornos, mascara = regiones_candidatas(img, hoja)
```

- Corre todo el proceso con la primera foto para **verlo antes de procesar las 196**.
- Esta celda es la que "movió" el estado aleatorio de GrabCut antes del ciclo principal (ver la etapa 5 de la celda 10).

```python
salida = img.copy()
cv2.drawContours(salida, [contorno_hoja], -1, (255, 0, 0), 3)
```

- `.copy()` trabaja sobre una copia, para no rayar la imagen original.
- Dibuja el borde de la hoja en **azul** (en BGR, (255, 0, 0) es azul) con grosor 3.

```python
for c in contornos:
    x, y, w, h = cv2.boundingRect(c)
    cv2.rectangle(salida, (x, y), (x + w, y + h), (0, 0, 255), 3)
```

- Para cada región dibuja su rectángulo en **rojo** (0, 0, 255 en BGR), desde la esquina superior izquierda hasta la inferior derecha.

```python
plt.figure(figsize=(16, 10))
plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original", fontsize=15)
plt.axis("off")
...
plt.tight_layout()
plt.show()
```

- `figure(figsize=(16, 10))` crea una figura de 16×10 pulgadas.
- `subplot(2, 2, k)` la divide en una cuadrícula de 2×2 y dibuja en la casilla k (1 a 4, de izquierda a derecha y de arriba abajo).
- `imshow` muestra la imagen. Las fotos en color se pasan a RGB primero; las máscaras se muestran con `cmap="gray"` (escala de grises).
- `axis("off")` oculta los ejes numéricos.
- `tight_layout()` ajusta los espacios para que nada se encime, y `show()` muestra la figura.
- Los 4 paneles son: original, máscara de la hoja, tejido no verde y regiones candidatas.

---

## Celda 22: procesar todo el dataset

Es el ciclo principal.

```python
filas = []
for ruta in archivos:
```

- `filas` es una lista vacía que irá acumulando un diccionario por cada recorte.
- El ciclo recorre las 196 fotos.

```python
    nombre_hoja = os.path.splitext(os.path.basename(ruta))[0]
```

- `basename` quita las carpetas: `bicho_mineiro2.jpg`.
- `splitext` separa el nombre de la extensión: `("bicho_mineiro2", ".jpg")`.
- `[0]` se queda con el nombre: `bicho_mineiro2`.

```python
    img, escala = cargar_imagen(ruta)
    hoja, _ = segmentar_hoja(img)
    contornos, mascara = regiones_candidatas(img, hoja)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
```

- Corre los pasos con cada foto. Aquí el contorno de la hoja no se necesita, por eso va a `_`.
- Además calcula la versión Lab de la foto completa, que se usa en la regla de etiqueta sugerida.

```python
    lados = []
    n_lesion = 0
```

- `lados` guarda el tamaño de cada recorte candidato; se usa después para los parches sanos.
- `n_lesion` cuenta cuántas candidatas se sugirieron como lesión.

### Parte A: regiones candidatas (archivos `_c`)

```python
    for i, c in enumerate(contornos):
```

- `enumerate` da el número de orden `i` (0, 1, 2…) junto con cada contorno `c`. El número se usa en el nombre del archivo.

```python
        cx, cy, lado = caja_cuadrada(c)
        recorte = recortar(img, cx, cy, lado)
```

- Calcula el cuadrado y recorta.

```python
        region = np.zeros(img.shape[:2], np.uint8)
        cv2.drawContours(region, [c], -1, 255, -1)
```

- Crea una máscara solo con **esta** región, rellena de blanco.

```python
        croma = np.sqrt((lab[..., 1][region > 0].astype(float) - 128) ** 2 +
                        (lab[..., 2][region > 0].astype(float) - 128) ** 2).mean()
        media_a = lab[..., 1][region > 0].mean()
```

- `lab[..., 1][region > 0]` toma **solo los valores del canal a\* dentro de la región**. Es indexación booleana: devuelve una lista con esos valores.
- `.astype(float)` evita el *overflow* de `uint8` al restar 128.
- Calcula el croma promedio y el a\* promedio de la región.

```python
        if media_a >= 130 and cv2.contourArea(c) >= 200 and croma >= 12:
            sugerida = "lesion"
            n_lesion += 1
        else:
            sugerida = "sana"
```

- **Regla automática de etiqueta sugerida:**
  - claramente rojiza o café (a\* ≥ 130);
  - **y** grande (área ≥ 200);
  - **y** con color (croma ≥ 12);
  - → lesión. Si no, sana.
- Esta regla es la que **se revisó a mano** después. Se equivocó en 131 de 2348 recortes, sobre todo con lesiones pálidas.
- `n_lesion += 1` es lo mismo que `n_lesion = n_lesion + 1`.

```python
        archivo = f"{nombre_hoja}_c{i:02d}.jpg"
```

- Un *f-string* (texto con `f` delante) mete variables entre `{}`.
- `{i:02d}` escribe `i` como entero de **2 dígitos con ceros a la izquierda**: 0 → `00` y 7 → `07`.
- Resultado: `bicho_mineiro2_c07.jpg`.

```python
        cv2.imwrite(os.path.join(RUTA_RECORTES, sugerida, archivo),
                    cv2.resize(recorte, (TAM_RECORTE, TAM_RECORTE), interpolation=cv2.INTER_AREA))
```

- Reduce el recorte a 64×64 y lo guarda como JPG en la carpeta de su etiqueta sugerida (`lesion` o `sana`).
- **Esa carpeta es la etiqueta.** Por eso, en la revisión manual, mover un archivo de carpeta equivalía a cambiar su etiqueta.

```python
        x, y, w, h = cv2.boundingRect(c)
        fila = {"archivo": archivo, "hoja": nombre_hoja, "tipo": "candidata",
                "sugerida": sugerida, "x": x, "y": y, "w": w, "h": h, "escala": escala}
        fila.update(caracteristicas(recorte, lado))
        filas.append(fila)
        lados.append(lado)
```

- Arma la fila con los **datos de identificación**: archivo, hoja (que después sirve para dividir por hoja), tipo, etiqueta sugerida y posición.
- `.update(...)` agrega al diccionario las 16 características. La fila queda con 9 + 16 = 25 columnas.
- `append` la agrega a la lista y guarda el lado del recorte.

### Parte B: parches de tejido sano (archivos `_s`)

**¿Para qué sirven?** Las candidatas son casi todas lesiones. Para tener suficientes ejemplos de "sana", se toman cuadrados de tejido verde limpio.

```python
    n_parches = max(3, n_lesion)
```

- Toma tantos parches como lesiones sugeridas tenga la hoja, con un mínimo de 3. Así **cada hoja aporta un número parecido de cada clase**, lo que equilibra las clases.

```python
    zona = cv2.erode(hoja, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    ys, xs = np.where(zona > 0)
```

- Erosiona la máscara de la hoja para alejarse **unos 12 px de la orilla**, y así evitar que el parche incluya el borde.
- `np.where(condición)`, usado con un solo argumento, devuelve las **coordenadas** donde se cumple: dos listas, filas (`ys`) y columnas (`xs`). Son los candidatos a centro de parche.

```python
    if len(lados) == 0:
        lados = [96]
```

- Si la hoja no tuvo candidatas, usa un tamaño por defecto de 96 px.

```python
    puestos = 0
    intentos = 0
    while puestos < n_parches and intentos < 300 and len(xs) > 0:
        intentos += 1
```

- Un ciclo `while` se repite mientras se cumplan las tres condiciones:
  - faltan parches por poner;
  - no se pasó de 300 intentos (protección para no quedar en un **ciclo infinito** en una hoja muy dañada);
  - hay posiciones válidas.

```python
        lado = int(random.choice(lados))
```

- El tamaño del parche se elige **al azar entre los tamaños de las candidatas de esa hoja**.
- **Detalle de diseño importante:** si los parches tuvieran todos el mismo tamaño, el modelo podría aprender "si `lado_px` = 96 → sana" sin mirar el color. Así se evita una pista falsa.

```python
        k = np.random.randint(len(xs))
        cx, cy = xs[k], ys[k]
        x0, y0 = int(cx - lado / 2), int(cy - lado / 2)
```

- Elige un punto al azar como centro y calcula la esquina superior izquierda.

```python
        if x0 < 0 or y0 < 0 or x0 + lado > img.shape[1] or y0 + lado > img.shape[0]:
            continue
```

- Si el cuadrado se sale de la foto, `continue` **salta al siguiente intento**.
- `img.shape[1]` es el ancho y `img.shape[0]` el alto.

```python
        dentro_hoja = (hoja[y0:y0 + lado, x0:x0 + lado] > 0).mean()
        con_mancha = (mascara[y0:y0 + lado, x0:x0 + lado] > 0).mean()
        if dentro_hoja < 0.9 or con_mancha > 0.01:
            continue
```

Mide dos proporciones dentro del cuadrado y lo rechaza si falla alguna:

- al menos el **90 %** debe estar sobre la hoja;
- como máximo el **1 %** puede ser tejido no verde. Debe ser tejido sano y limpio.

```python
        recorte = img[y0:y0 + lado, x0:x0 + lado]
        archivo = f"{nombre_hoja}_s{puestos:02d}.jpg"
        cv2.imwrite(os.path.join(RUTA_SANA, archivo),
                    cv2.resize(recorte, (TAM_RECORTE, TAM_RECORTE), interpolation=cv2.INTER_AREA))
        fila = {"archivo": archivo, "hoja": nombre_hoja, "tipo": "parche",
                "sugerida": "sana", "x": x0, "y": y0, "w": lado, "h": lado, "escala": escala}
        fila.update(caracteristicas(recorte, lado))
        filas.append(fila)
        puestos += 1
```

- Igual que con las candidatas, pero:
  - aquí no hace falta `copyMakeBorder`, porque ya se comprobó que el cuadrado cabe;
  - se guarda directamente en `sana` con el sufijo `_s`;
  - `tipo` es `"parche"`.

```python
print("Regiones guardadas: ", len(filas))
```

- Cuenta el total: **2348** (1289 candidatas y 1059 parches).

---

## Celda 24: guardar la tabla

```python
df = pd.DataFrame(filas)
df.to_csv(os.path.join(RUTA_INTERIM, "caracteristicas_regiones.csv"), index=False)
print(df.shape)
print(df.head())
```

- `pd.DataFrame(filas)` convierte la lista de diccionarios en una **tabla**: cada diccionario es una fila y cada clave una columna.
- `to_csv` guarda la tabla en un archivo de texto separado por comas. `index=False` evita guardar la columna de números de fila (0, 1, 2…).
- `shape` muestra (filas, columnas) = (2348, 25).
- `head()` muestra las primeras 5 filas.

**Este CSV es la entrada del notebook 02**, que le agrega la etiqueta final según la carpeta donde quedó cada recorte después de la revisión manual.

---

## Celda 26: resumen de la sugerencia

```python
conteo = df.groupby(["tipo", "sugerida"]).size()
print(conteo)
```

- `groupby` agrupa por tipo (candidata o parche) y por etiqueta sugerida.
- `size()` cuenta cuántos hay en cada grupo.

```python
plt.figure(figsize=(10, 8))
df["sugerida"].value_counts().plot(kind="bar", color=["green", "brown"])
...
plt.show()
```

- `value_counts()` cuenta cuántas veces aparece cada etiqueta.
- `.plot(kind="bar")` dibuja la gráfica de barras directamente desde pandas.
- El resto es el formato habitual: título, ejes, cuadrícula.

---

## Celda 28: muestra visual de recortes

```python
plt.figure(figsize=(12, 7))
for j, clase in enumerate(["lesion", "sana"]):
    muestra = df[df["sugerida"] == clase].sample(8, random_state=1)
```

- `df[df["sugerida"] == clase]` filtra las filas de esa clase.
- `.sample(8, random_state=1)` toma 8 filas al azar, siempre las mismas gracias a la semilla.

```python
    for i, archivo in enumerate(muestra["archivo"]):
        rec = cv2.imread(os.path.join(RUTA_RECORTES, clase, archivo))
        plt.subplot(2, 8, j * 8 + i + 1)
        plt.imshow(cv2.cvtColor(rec, cv2.COLOR_BGR2RGB))
        plt.title(clase, fontsize=10)
        plt.axis("off")
```

- Lee cada recorte de su carpeta y lo dibuja en una cuadrícula de 2 filas × 8 columnas.
- `j * 8 + i + 1` calcula la casilla:
  - fila 1 (lesión, j = 0): casillas 1 a 8;
  - fila 2 (sana, j = 1): casillas 9 a 16.
- ⚠️ Si hoy se corriera **solo esta celda**, podría fallar: después de la revisión, algunos recortes ya no están en la carpeta de su etiqueta sugerida. Es una razón más para no volver a correr este notebook.

---

## El flujo completo en una línea

**foto** → reducir a 1024 px → **separar la hoja** (Lab + Otsu + GrabCut) → **buscar el tejido no verde** dentro de la hoja (a\* > 126 y S > 40) → limpiar (apertura y cierre) → **cada mancha de al menos 150 px es una candidata** → recorte cuadrado con 25 % de margen → **16 números** + imagen de 64×64 → tabla CSV y carpetas `lesion`/`sana`.
