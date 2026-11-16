"""
Curso: Inteligencia Artificial - IA
Tema: Proyecto Final - Deteccion de regiones enfermas en hojas de cafe
Parte 6: Script de inferencia (prueba del profesor)
Universidad del Magdalena - UNIMAG

Integrantes:
- Robert Eloy Gonzalez Cabarcas
- Laura Sofia Perez Hernandez
- Jose Alejandro Rodriguez Rincones
- Esteban Camilo Puello Diaz

Uso (desde la carpeta del proyecto, con el .venv activo):
    python src/inferencia.py ruta/de/la/imagen.jpg

Pasos:
1. Carga los 6 modelos guardados (4 .joblib, MLP y CNN .keras) y el escalador del MLP.
2. Procesa la imagen con OpenCV igual que en el entrenamiento (src/procesamiento.py):
   segmenta la hoja, busca las regiones candidatas (tejido no verde) y de cada una saca
   las 16 caracteristicas y el recorte de 64x64.
3. Clasifica cada region con los 6 modelos POR SEPARADO (sin votacion: el proyecto no
   permite ensambles) y muestra la clase de cada region y su recuadro en la imagen.
"""

# %% Librerias
import os
import sys

# oculta los mensajes internos de TensorFlow para que la salida se lea mejor
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import cv2
import joblib
import matplotlib.pyplot as plt
import keras

from procesamiento import NOMBRES_X, leer_imagen, procesar_imagen

# %% Rutas
# relativas a este archivo, asi el script funciona desde cualquier carpeta
RUTA_SRC = os.path.dirname(os.path.abspath(__file__))
RUTA_PROYECTO = os.path.dirname(RUTA_SRC)
RUTA_MODELOS = os.path.join(RUTA_PROYECTO, "models")
RUTA_SALIDA = os.path.join(RUTA_PROYECTO, "reports", "inferencia")

# %% Nombres de las clases
# mismo orden que en el entrenamiento: 0 = lesion, 1 = sana
class_names = ["lesion", "sana"]

# colores de los recuadros en BGR (OpenCV): rojo = lesion, verde = sana
COLORES = {"lesion": (0, 0, 255), "sana": (0, 170, 0)}
COLOR_HOJA = (255, 0, 0)

# modelos clasicos: nombre para mostrar y nombre del archivo
MODELOS_CLASICOS = [("SVM", "svm"),
                    ("KNN", "knn"),
                    ("Arbol de decision", "arbol"),
                    ("Regresion logistica", "logistica")]


# %% Cargar los modelos guardados
def cargar_modelos():
    clasicos = {}
    for nombre, archivo in MODELOS_CLASICOS:
        clasicos[nombre] = joblib.load(os.path.join(RUTA_MODELOS, f"modelo_{archivo}.joblib"))
    escalador = joblib.load(os.path.join(RUTA_MODELOS, "escalador_mlp.joblib"))
    mlp = keras.models.load_model(os.path.join(RUTA_MODELOS, "modelo_mlp.keras"))
    cnn = keras.models.load_model(os.path.join(RUTA_MODELOS, "modelo_cnn.keras"))
    return clasicos, escalador, mlp, cnn


# %% Clasificar las regiones con cada modelo
# devuelve {modelo: (predicciones, confianza)}; la confianza solo existe en las redes (softmax)
def clasificar(regiones, clasicos, escalador, mlp, cnn):
    resultados = {}

    # modelos clasicos: las 16 caracteristicas tal cual (el escalador va dentro del Pipeline)
    x = pd.DataFrame([r["caracteristicas"] for r in regiones])[NOMBRES_X]
    for nombre, modelo in clasicos.items():
        resultados[nombre] = (modelo.predict(x).astype(int), None)

    # MLP: las mismas 16 caracteristicas, normalizadas con el escalador del notebook 04
    x_mlp = escalador.transform(x.values.astype("float32"))
    probs = mlp.predict(x_mlp, verbose=0)
    resultados["MLP"] = (np.argmax(probs, axis=1), probs.max(axis=1))

    # CNN: los recortes de 64x64 en RGB divididos por 255
    x_cnn = np.array([r["recorte_cnn"] for r in regiones])
    probs = cnn.predict(x_cnn, verbose=0)
    resultados["CNN"] = (np.argmax(probs, axis=1), probs.max(axis=1))

    return resultados


# %% Imprimir el resultado de cada region
def imprimir(regiones, resultados):
    for i, region in enumerate(regiones):
        x, y, w, h = region["caja"]
        print(f"\nRegion {i + 1} - x={x} y={y} ancho={w} alto={h}")
        for nombre, (preds, confianza) in resultados.items():
            print(f"   {nombre}: {class_names[int(preds[i])]}", end="")
            if confianza is not None:
                print(f" - Confianza: {confianza[i]:0.2f}", end="")
            print()

    print("\nResumen por modelo (cada modelo por separado):")
    for nombre, (preds, _) in resultados.items():
        n_lesion = int((preds == 0).sum())
        print(f"   {nombre}: {n_lesion} regiones con lesion y {len(preds) - n_lesion} sanas")


# %% Dibujar los recuadros de un modelo sobre la imagen
def dibujar(img, contorno_hoja, regiones, preds):
    salida = img.copy()
    cv2.drawContours(salida, [contorno_hoja], -1, COLOR_HOJA, 2)
    for i, region in enumerate(regiones):
        x, y, w, h = region["caja"]
        color = COLORES[class_names[int(preds[i])]]
        cv2.rectangle(salida, (x, y), (x + w, y + h), color, 3)
        # numero de la region encima del recuadro (debajo si no cabe)
        y_texto = y - 6 if y > 25 else y + h + 22
        cv2.putText(salida, str(i + 1), (x, y_texto), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color, 2)
    return cv2.cvtColor(salida, cv2.COLOR_BGR2RGB)


# %% Figura con un panel por modelo
def graficar(img, contorno_hoja, regiones, resultados, nombre_imagen):
    # foto horizontal o vertical: se ajusta el tamano para que cada panel se vea grande
    alto, ancho = img.shape[:2]
    plt.figure(figsize=(18, 9) if ancho >= alto else (15, 16))
    for k, (nombre, (preds, _)) in enumerate(resultados.items()):
        n_lesion = int((preds == 0).sum())
        plt.subplot(2, 3, k + 1)
        plt.imshow(dibujar(img, contorno_hoja, regiones, preds))
        plt.title(f"{nombre}: {n_lesion} lesion - {len(preds) - n_lesion} sana", fontsize=15)
        plt.axis("off")
    plt.suptitle(f"{nombre_imagen}  (rojo = lesion, verde = sana, azul = hoja detectada)",
                 fontsize=18)
    # deja espacio arriba para el titulo general
    plt.tight_layout(rect=(0, 0, 1, 0.96))

    os.makedirs(RUTA_SALIDA, exist_ok=True)
    archivo = os.path.join(RUTA_SALIDA, f"resultado_{os.path.splitext(nombre_imagen)[0]}.png")
    plt.savefig(archivo, dpi=100, bbox_inches="tight")
    print("\nFigura guardada en: ", archivo)
    plt.show()


# %% Programa principal
def main():
    if len(sys.argv) != 2:
        print("Uso: python src/inferencia.py ruta/de/la/imagen.jpg")
        sys.exit(1)
    ruta = sys.argv[1]
    nombre_imagen = os.path.basename(ruta)

    # validar la imagen antes de cargar los modelos
    if not os.path.isfile(ruta):
        print("No existe el archivo: ", ruta)
        sys.exit(1)
    if leer_imagen(ruta) is None:
        print("El archivo no es una imagen que OpenCV pueda abrir: ", ruta)
        sys.exit(1)

    print("Cargando modelos...")
    clasicos, escalador, mlp, cnn = cargar_modelos()

    print("Procesando la imagen: ", nombre_imagen)
    try:
        img, contorno_hoja, regiones = procesar_imagen(ruta)
    except (ValueError, cv2.error):
        # segmentar_hoja falla si no encuentra ningun objeto distinto del fondo
        print("No se encontro una hoja en la imagen. Los modelos se entrenaron con fotos de una")
        print("hoja sobre un fondo claro y uniforme.")
        sys.exit(1)

    # las coordenadas de las regiones son de la imagen de trabajo (lado mayor de 1024 px)
    print("Hoja detectada (contorno azul). Imagen de trabajo:", img.shape[1], "x", img.shape[0], "px")
    print("Regiones candidatas (tejido no verde): ", len(regiones))
    if len(regiones) == 0:
        print("No se encontraron regiones con tejido no verde: no hay nada que clasificar.")
        return

    resultados = clasificar(regiones, clasicos, escalador, mlp, cnn)
    imprimir(regiones, resultados)
    graficar(img, contorno_hoja, regiones, resultados, nombre_imagen)


if __name__ == "__main__":
    main()
