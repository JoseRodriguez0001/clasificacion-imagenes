"""
Curso: Inteligencia Artificial - IA
Tema: Proyecto Final - Deteccion de regiones enfermas en hojas de cafe
Parte 6: Tabla comparativa de los 6 modelos (ML clasico vs MLP vs CNN)
Universidad del Magdalena - UNIMAG

Integrantes:
- Robert Eloy Gonzalez Cabarcas
- Laura Sofia Perez Hernandez
- Jose Alejandro Rodriguez Rincones
- Esteban Camilo Puello Diaz

No entrena nada: junta las metricas que guardaron los notebooks 03, 04 y 05 en reports/
(todas calculadas sobre el mismo conjunto de prueba: 652 regiones de 59 hojas no vistas).
Cada modelo se evaluo por separado (sin ensambles); aqui solo se ponen lado a lado.
"""

# %% Librerias
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# %% Rutas
RUTA_REPORTES = os.path.join("..", "reports")
RUTA_FIGURAS = os.path.join(RUTA_REPORTES, "figuras")
os.makedirs(RUTA_FIGURAS, exist_ok=True)

# %% Cargar las metricas de cada notebook
clasicos = pd.read_csv(os.path.join(RUTA_REPORTES, "metricas_clasicos.csv"))
mlp = pd.read_csv(os.path.join(RUTA_REPORTES, "metricas_mlp.csv"))
cnn = pd.read_csv(os.path.join(RUTA_REPORTES, "metricas_cnn.csv"))

# f1_validacion solo existe en los clasicos (GridSearchCV); no se usa en la comparacion
clasicos = clasicos.drop(columns=["f1_validacion"])

tabla = pd.concat([clasicos, mlp, cnn], ignore_index=True)

# %% Tipo de modelo y datos de entrada
tipo = {"SVM": "ML clasico", "KNN": "ML clasico", "Arbol de decision": "ML clasico",
        "Regresion logistica": "ML clasico", "MLP": "Deep learning", "CNN": "Deep learning"}
entrada = {"SVM": "16 caracteristicas", "KNN": "16 caracteristicas",
           "Arbol de decision": "16 caracteristicas", "Regresion logistica": "16 caracteristicas",
           "MLP": "16 caracteristicas", "CNN": "recorte 64x64"}

tabla.insert(1, "tipo", tabla["modelo"].map(tipo))
tabla.insert(2, "entrada", tabla["modelo"].map(entrada))

# %% Prueba exigente: solo regiones candidatas
# los parches de tejido verde (_s) son faciles; en la prueba del profesor solo se clasifican las
# manchas que encuentra OpenCV (_c). 355 candidatas en prueba: 326 lesion y 29 sana.
# Estos valores NO estan en ningun CSV: se copiaron de la salida de la celda
# "Prueba mas exigente: solo regiones candidatas" de los notebooks 03, 04 y 05.
# Si se reentrena algun modelo, hay que actualizarlos aqui.
candidatas = {
    "SVM": (0.972, 0.912),
    "KNN": (0.963, 0.890),
    "Arbol de decision": (0.952, 0.856),
    "Regresion logistica": (0.949, 0.850),
    "MLP": (0.966, 0.897),
    "CNN": (0.980, 0.939),
}
tabla["accuracy_candidatas"] = tabla["modelo"].map(lambda m: candidatas[m][0])
tabla["f1_macro_candidatas"] = tabla["modelo"].map(lambda m: candidatas[m][1])

# %% Tabla comparativa final
# ordenada por f1 macro en candidatas: es la metrica que mejor describe la prueba del profesor
tabla = tabla.sort_values("f1_macro_candidatas", ascending=False).reset_index(drop=True)
tabla.insert(0, "puesto", np.arange(1, len(tabla) + 1))
tabla.to_csv(os.path.join(RUTA_REPORTES, "comparacion_modelos.csv"), index=False)

pd.set_option("display.width", 200)
print(tabla.to_string(index=False))

# %% Mejor modelo por metrica
metricas = ["accuracy", "precision_lesion", "recall_lesion", "f1_lesion", "f1_macro",
            "accuracy_candidatas", "f1_macro_candidatas"]
for m in metricas:
    fila = tabla.loc[tabla[m].idxmax()]
    print(f"{m:22s} -> {fila['modelo']} ({fila[m]:0.3f})")

# %% Promedio por familia de modelos
print(tabla.groupby("tipo")[metricas].mean().round(3).to_string())

# %% Grafica comparativa - conjunto de prueba completo
metricas_grafica = ["accuracy", "precision_lesion", "recall_lesion", "f1_macro"]
posiciones = np.arange(len(tabla))
ancho = 0.2

plt.figure(figsize=(14, 8))
for i, m in enumerate(metricas_grafica):
    plt.bar(posiciones + i * ancho, tabla[m], ancho, label=m, edgecolor="black")
plt.xticks(posiciones + ancho * 1.5, tabla["modelo"], fontsize=12)
plt.ylim(0.9, 1.0)
plt.title("Comparacion de los 6 modelos (conjunto de prueba)", fontsize=20)
plt.ylabel("Valor", fontsize=15)
plt.grid(True, axis="y")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RUTA_FIGURAS, "comparacion_6_modelos.png"), dpi=120, bbox_inches="tight")
plt.show()

# %% Grafica: prueba completa vs solo candidatas
# muestra cuanto baja cada modelo cuando se quitan los parches faciles de tejido verde
ancho = 0.35

plt.figure(figsize=(14, 8))
plt.bar(posiciones - ancho / 2, tabla["f1_macro"], ancho, label="Prueba completa (652 regiones)",
        color="green", edgecolor="black")
plt.bar(posiciones + ancho / 2, tabla["f1_macro_candidatas"], ancho,
        label="Solo candidatas de OpenCV (355 regiones)", color="brown", edgecolor="black")
for i in range(len(tabla)):
    plt.text(posiciones[i] - ancho / 2, tabla["f1_macro"][i] + 0.003,
             f"{tabla['f1_macro'][i]:0.3f}", ha="center", fontsize=11)
    plt.text(posiciones[i] + ancho / 2, tabla["f1_macro_candidatas"][i] + 0.003,
             f"{tabla['f1_macro_candidatas'][i]:0.3f}", ha="center", fontsize=11)
plt.xticks(posiciones, tabla["modelo"], fontsize=12)
plt.ylim(0.8, 1.0)
plt.title("F1 macro: prueba completa vs solo regiones candidatas", fontsize=20)
plt.ylabel("F1 macro", fontsize=15)
plt.grid(True, axis="y")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RUTA_FIGURAS, "comparacion_candidatas.png"), dpi=120, bbox_inches="tight")
plt.show()

# %% Las 6 matrices de confusion juntas
# se leen las figuras que guardaron los notebooks 03, 04 y 05 (mismo conjunto de prueba)
archivos = {"SVM": "svm", "KNN": "knn", "Arbol de decision": "arbol",
            "Regresion logistica": "logistica", "MLP": "mlp", "CNN": "cnn"}

plt.figure(figsize=(18, 11))
for k, (nombre, archivo) in enumerate(archivos.items()):
    plt.subplot(2, 3, k + 1)
    plt.imshow(plt.imread(os.path.join(RUTA_FIGURAS, f"matriz_{archivo}.png")))
    plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(RUTA_FIGURAS, "matrices_6_modelos.png"), dpi=120, bbox_inches="tight")
plt.show()
