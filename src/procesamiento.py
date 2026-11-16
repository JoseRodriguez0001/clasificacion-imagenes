"""
Curso: Inteligencia Artificial - IA
Tema: Proyecto Final - Deteccion de regiones enfermas en hojas de cafe
Procesamiento con OpenCV para el script de inferencia
Universidad del Magdalena - UNIMAG

Integrantes:
- Robert Eloy Gonzalez Cabarcas
- Laura Sofia Perez Hernandez
- Jose Alejandro Rodriguez Rincones
- Esteban Camilo Puello Diaz

Funciones copiadas SIN CAMBIOS del notebook 01_extraccion_regiones.ipynb (salvo la lectura del
archivo en cargar_imagen, ver el comentario de esa funcion).
Una imagen nueva se tiene que procesar exactamente igual que las imagenes de entrenamiento:
si cambia un umbral o el tamano de trabajo, los modelos reciben numeros distintos a los que
aprendieron y se equivocan sin dar ningun error.
Si se modifica algo aqui, hay que modificarlo tambien en el notebook 01 (y rehacer todo).
"""

# %% Librerias
import numpy as np
import cv2

# %% Parametros (los mismos del notebook 01)
LADO_MAX = 1024        # lado mayor de trabajo en pixeles
TAM_RECORTE = 64       # tamano final de cada recorte
AREA_MINIMA = 150      # area minima de una region candidata
UMBRAL_A = 126         # canal a* de Lab: por encima ya no es verde
UMBRAL_S = 40          # saturacion minima para no tomar brillos ni fondo

# %% Nombres de las caracteristicas (mismo orden con el que se entrenaron los modelos)
NOMBRES_X = ["lado_px", "area_mancha", "perimetro", "circularidad", "solidez",
             "relacion_aspecto", "proporcion_mancha",
             "media_h", "media_s", "media_v", "desv_v",
             "media_a", "media_b", "desv_a", "contraste", "densidad_bordes"]


# %% Funcion para cargar y redimensionar
# unico cambio respecto al notebook 01: alli se lee con cv2.imread(ruta), que en Windows no abre
# rutas con tildes o enes (por ejemplo "Imágenes"). np.fromfile + cv2.imdecode leen el mismo
# archivo con el mismo decodificador, asi que la imagen queda identica
def leer_imagen(ruta):
    datos = np.fromfile(ruta, np.uint8)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)

def cargar_imagen(ruta):
    img = leer_imagen(ruta)
    alto, ancho = img.shape[:2]
    escala = LADO_MAX / max(alto, ancho)
    img = cv2.resize(img, (int(ancho * escala), int(alto * escala)),
                     interpolation=cv2.INTER_AREA)
    return img, escala


# %% Segmentacion de la hoja
def segmentar_hoja(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (7, 7), 0)

    # color del fondo tomado del borde de la foto
    borde = np.concatenate([lab[:15].reshape(-1, 3), lab[-15:].reshape(-1, 3),
                            lab[:, :15].reshape(-1, 3), lab[:, -15:].reshape(-1, 3)])
    fondo = np.median(borde, axis=0)

    # distancia de cada pixel al color del fondo
    distancia = np.sqrt(((lab - fondo) ** 2).sum(axis=2))
    croma = np.sqrt((lab[..., 1] - 128) ** 2 + (lab[..., 2] - 128) ** 2)
    dist8 = np.clip(distancia * 2, 0, 255).astype(np.uint8)
    umbral, _ = cv2.threshold(dist8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    probable = (dist8 > umbral).astype(np.uint8)

    # semillas para GrabCut
    seguro = cv2.erode(probable, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    marca = np.full(img.shape[:2], cv2.GC_PR_BGD, np.uint8)
    marca[probable > 0] = cv2.GC_PR_FGD
    marca[(croma < 7) & (lab[..., 0] > fondo[0] - 25)] = cv2.GC_BGD
    marca[seguro > 0] = cv2.GC_FGD
    marco = np.zeros(img.shape[:2], bool)
    marco[:8] = True
    marco[-8:] = True
    marco[:, :8] = True
    marco[:, -8:] = True
    marca[marco & (probable == 0)] = cv2.GC_BGD
    marca[marco & (croma < 12)] = cv2.GC_BGD

    modelo_fondo = np.zeros((1, 65), np.float64)
    modelo_hoja = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, marca, None, modelo_fondo, modelo_hoja, 4, cv2.GC_INIT_WITH_MASK)

    mascara = np.where((marca == cv2.GC_FGD) | (marca == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))

    # nos quedamos con el contorno mas grande
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contorno = max(contornos, key=cv2.contourArea)
    hoja = np.zeros_like(mascara)
    cv2.drawContours(hoja, [contorno], -1, 255, -1)
    return hoja, contorno


# %% Mascara de tejido no verde
def mascara_no_verde(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    canal_a = cv2.GaussianBlur(lab[..., 1], (5, 5), 0)
    mascara = ((canal_a > UMBRAL_A) & (hsv[..., 1] > UMBRAL_S)).astype(np.uint8) * 255
    return mascara


# %% Regiones candidatas dentro de la hoja
def regiones_candidatas(img, hoja):
    mascara = cv2.bitwise_and(mascara_no_verde(img), hoja)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos = [c for c in contornos if cv2.contourArea(c) >= AREA_MINIMA]
    return contornos, mascara


# %% Recorte cuadrado alrededor de una region
def recortar(img, cx, cy, lado):
    mitad = lado // 2
    borde = cv2.copyMakeBorder(img, mitad, mitad, mitad, mitad, cv2.BORDER_REPLICATE)
    x0 = int(cx)
    y0 = int(cy)
    recorte = borde[y0:y0 + 2 * mitad, x0:x0 + 2 * mitad]
    return recorte

def caja_cuadrada(contorno):
    x, y, w, h = cv2.boundingRect(contorno)
    lado = int(max(w, h) * 1.25)
    lado = max(lado, 48)
    return x + w / 2, y + h / 2, lado


# %% Caracteristicas de una region
# se calculan sobre el recorte para que sean iguales en entrenamiento y en la prueba del profesor
def caracteristicas(recorte, lado):
    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(recorte, cv2.COLOR_BGR2LAB)
    gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)

    # forma de la mancha mas grande dentro del recorte
    mancha = mascara_no_verde(recorte)
    contornos, _ = cv2.findContours(mancha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = perimetro = circularidad = solidez = aspecto = 0.0
    if len(contornos) > 0:
        c = max(contornos, key=cv2.contourArea)
        area = cv2.contourArea(c)
        perimetro = cv2.arcLength(c, True)
        if perimetro > 0:
            circularidad = 4 * np.pi * area / (perimetro ** 2)
        area_casco = cv2.contourArea(cv2.convexHull(c))
        if area_casco > 0:
            solidez = area / area_casco
        _, _, w, h = cv2.boundingRect(c)
        aspecto = w / h
    proporcion = (mancha > 0).mean()

    # color y textura del recorte completo
    bordes = cv2.Canny(gris, 50, 150)
    fila = {
        "lado_px": lado,
        "area_mancha": area,
        "perimetro": perimetro,
        "circularidad": circularidad,
        "solidez": solidez,
        "relacion_aspecto": aspecto,
        "proporcion_mancha": proporcion,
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


# %% Recorte para la CNN
# igual que los recortes con los que se entreno la CNN: el notebook 01 los reduce a 64x64
# y los guarda en JPG (la compresion cambia un poco los pixeles), y el notebook 05 los lee,
# los pasa de BGR a RGB y los divide por 255
def recorte_cnn(recorte):
    pequeno = cv2.resize(recorte, (TAM_RECORTE, TAM_RECORTE), interpolation=cv2.INTER_AREA)
    _, archivo_jpg = cv2.imencode(".jpg", pequeno)
    pequeno = cv2.imdecode(archivo_jpg, cv2.IMREAD_COLOR)
    pequeno = cv2.cvtColor(pequeno, cv2.COLOR_BGR2RGB)
    return pequeno.astype("float32") / 255.0


# %% Procesar una imagen completa
# mismos pasos que la celda "Procesar todo el dataset" del notebook 01, solo para las regiones
# candidatas (en una foto nueva no hay parches de tejido sano: se clasifica lo que encuentra OpenCV)
def procesar_imagen(ruta):
    # GrabCut arranca sus modelos de color con k-means, que usa el generador aleatorio de OpenCV:
    # la misma foto puede dar una segmentacion algo distinta segun cuantas veces se haya llamado
    # antes. Con la semilla fija cada foto se procesa siempre igual (0 = estado inicial de OpenCV)
    cv2.setRNGSeed(0)
    img, escala = cargar_imagen(ruta)
    hoja, contorno_hoja = segmentar_hoja(img)
    contornos, _ = regiones_candidatas(img, hoja)

    regiones = []
    for c in contornos:
        cx, cy, lado = caja_cuadrada(c)
        recorte = recortar(img, cx, cy, lado)
        regiones.append({
            "caja": cv2.boundingRect(c),
            "caracteristicas": caracteristicas(recorte, lado),
            "recorte_cnn": recorte_cnn(recorte),
        })
    return img, contorno_hoja, regiones
