"""
Curso: Inteligencia Artificial - IA
Tema: Proyecto Final - Deteccion de regiones enfermas en hojas de cafe
Parte 3: Machine Learning clasico (SVM, KNN, Arbol de decision, Regresion logistica)
Universidad del Magdalena - UNIMAG

Integrantes:
- Robert Eloy Gonzalez Cabarcas
- Laura Sofia Perez Hernandez
- Jose Alejandro Rodriguez Rincones
- Esteban Camilo Puello Diaz

Cada modelo se entrena y se evalua por separado (sin ensambles).
Los hiperparametros se eligen con validacion cruzada por hoja sobre el conjunto de entrenamiento.
"""

# %% Librerias
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

# %% Rutas
RUTA_PROCESSED = os.path.join("..", "data", "processed")
RUTA_MODELOS = os.path.join("..", "models")
RUTA_REPORTES = os.path.join("..", "reports")
RUTA_FIGURAS = os.path.join(RUTA_REPORTES, "figuras")
os.makedirs(RUTA_MODELOS, exist_ok=True)
os.makedirs(RUTA_FIGURAS, exist_ok=True)

# %% Cargar el DataFrame
df = pd.read_csv(os.path.join(RUTA_PROCESSED, "dataset_regiones.csv"))
print(df.shape)

NOMBRES_X = ["lado_px", "area_mancha", "perimetro", "circularidad", "solidez",
             "relacion_aspecto", "proporcion_mancha",
             "media_h", "media_s", "media_v", "desv_v",
             "media_a", "media_b", "desv_a", "contraste", "densidad_bordes"]

# lesion = 0, sana = 1 (LabelEncoder del notebook 02)
class_names = ["lesion", "sana"]

# %% Entrenamiento y prueba (division por hoja hecha en el notebook 02)
train = df[df["conjunto"] == "train"]
test = df[df["conjunto"] == "test"]

x_train = train[NOMBRES_X]
y_train = train["y"]
grupos_train = train["hoja"]

x_test = test[NOMBRES_X]
y_test = test["y"]

print("Datos de entrenamiento: ", x_train.shape)
print("Datos de testeo: ", x_test.shape)
print("Hojas en entrenamiento: ", grupos_train.nunique())
print("Hojas en testeo: ", test["hoja"].nunique())

# %% Validacion cruzada por hoja
# 5 grupos de hojas: una hoja nunca queda en entrenamiento y validacion a la vez
validacion = GroupKFold(n_splits=5)

# %% Funciones de apoyo
resultados = []

def entrenar(nombre, modelo, parametros):
    # busqueda de hiperparametros con f1 macro
    busqueda = GridSearchCV(modelo, parametros, cv=validacion, scoring="f1_macro", n_jobs=-1)
    inicio = time.time()
    busqueda.fit(x_train, y_train, groups=grupos_train)
    segundos = time.time() - inicio
    print(f"{nombre} - mejores parametros: {busqueda.best_params_}")
    print(f"{nombre} - f1 en validacion cruzada: {busqueda.best_score_:0.3f}  ({segundos:0.1f} s)")
    return busqueda.best_estimator_, busqueda.best_score_

def evaluar(nombre, modelo, f1_cv, archivo):
    preds = modelo.predict(x_test)
    fila = {
        "modelo": nombre,
        "f1_validacion": f1_cv,
        "accuracy": accuracy_score(y_test, preds),
        "precision_lesion": precision_score(y_test, preds, pos_label=0),
        "recall_lesion": recall_score(y_test, preds, pos_label=0),
        "f1_lesion": f1_score(y_test, preds, pos_label=0),
        "f1_macro": f1_score(y_test, preds, average="macro"),
    }
    resultados.append(fila)
    print(classification_report(y_test, preds, target_names=class_names, digits=3))

    # matriz de confusion
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 20}
    )
    plt.title(f'Matriz de Confusion - {nombre}', fontsize=20)
    plt.ylabel('Clase Real (True)', fontsize=15)
    plt.xlabel('Clase Predicha (Predicted)', fontsize=15)
    plt.savefig(os.path.join(RUTA_FIGURAS, f"matriz_{archivo}.png"), dpi=120, bbox_inches="tight")
    plt.show()

    # guardar el modelo
    joblib.dump(modelo, os.path.join(RUTA_MODELOS, f"modelo_{archivo}.joblib"))
    print("Guardado: ", f"modelo_{archivo}.joblib")

# %% Modelo 1: SVM
# kernel RBF; C controla que tanto castiga los errores y gamma el alcance de cada punto
svm = Pipeline([
    ("escalar", StandardScaler()),
    ("svm", SVC(kernel="rbf", random_state=1))
])
parametros_svm = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", 0.01, 0.1, 1],
}
mejor_svm, f1_svm = entrenar("SVM", svm, parametros_svm)
evaluar("SVM", mejor_svm, f1_svm, "svm")

# %% Modelo 2: KNN
# k vecinos; el escalado es obligatorio porque usa distancias
knn = Pipeline([
    ("escalar", StandardScaler()),
    ("knn", KNeighborsClassifier())
])
parametros_knn = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
    "knn__weights": ["uniform", "distance"],
}
mejor_knn, f1_knn = entrenar("KNN", knn, parametros_knn)
evaluar("KNN", mejor_knn, f1_knn, "knn")

# %% Modelo 3: Arbol de decision
# max_depth y min_samples_leaf limitan el crecimiento para no memorizar
arbol = DecisionTreeClassifier(random_state=1)
parametros_arbol = {
    "max_depth": [3, 5, 7, 10, None],
    "min_samples_leaf": [1, 5, 10, 20],
    "criterion": ["gini", "entropy"],
}
mejor_arbol, f1_arbol = entrenar("Arbol de decision", arbol, parametros_arbol)
evaluar("Arbol de decision", mejor_arbol, f1_arbol, "arbol")

# %% Modelo 4: Regresion logistica
# C es el inverso de la regularizacion L2: C pequeno = mas regularizacion
logistica = Pipeline([
    ("escalar", StandardScaler()),
    ("logistica", LogisticRegression(max_iter=2000))
])
parametros_logistica = {
    "logistica__C": [0.001, 0.01, 0.1, 1, 10, 100],
}
mejor_logistica, f1_logistica = entrenar("Regresion logistica", logistica, parametros_logistica)
evaluar("Regresion logistica", mejor_logistica, f1_logistica, "logistica")

# %% Tabla comparativa
tabla = pd.DataFrame(resultados).round(3)
tabla.to_csv(os.path.join(RUTA_REPORTES, "metricas_clasicos.csv"), index=False)
print(tabla.to_string(index=False))

# %% Prueba mas exigente: solo regiones candidatas
# los parches de tejido verde (_s) son faciles; aqui solo se evaluan las manchas que encontro OpenCV (_c)
candidatas = test["archivo"].str.contains("_c")
print("Regiones candidatas en prueba: ", candidatas.sum())
print(test[candidatas]["etiqueta"].value_counts())

for nombre, modelo in [("SVM", mejor_svm), ("KNN", mejor_knn),
                       ("Arbol de decision", mejor_arbol), ("Regresion logistica", mejor_logistica)]:
    preds = modelo.predict(x_test[candidatas])
    print(f"{nombre}: accuracy {accuracy_score(y_test[candidatas], preds):0.3f}  "
          f"f1 macro {f1_score(y_test[candidatas], preds, average='macro'):0.3f}")

# %% Grafica comparativa
metricas = ["accuracy", "precision_lesion", "recall_lesion", "f1_macro"]
posiciones = np.arange(len(tabla))
ancho = 0.2

plt.figure(figsize=(12, 8))
for i, m in enumerate(metricas):
    plt.bar(posiciones + i * ancho, tabla[m], ancho, label=m)
plt.xticks(posiciones + ancho * 1.5, tabla["modelo"], fontsize=12)
plt.ylim(0.8, 1.0)
plt.title("Comparacion de modelos clasicos (conjunto de prueba)", fontsize=20)
plt.ylabel("Valor", fontsize=15)
plt.grid(True, axis="y")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RUTA_FIGURAS, "comparacion_clasicos.png"), dpi=120, bbox_inches="tight")
plt.show()

# %% Importancia de caracteristicas segun el arbol
importancia = pd.Series(mejor_arbol.feature_importances_, index=NOMBRES_X).sort_values()

plt.figure(figsize=(10, 8))
importancia.plot(kind="barh", color="brown")
plt.title("Importancia de las caracteristicas - Arbol", fontsize=20)
plt.xlabel("Importancia", fontsize=15)
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(RUTA_FIGURAS, "importancia_arbol.png"), dpi=120, bbox_inches="tight")
plt.show()

# %% Prueba de carga de los modelos guardados
# asi los usara el script de inferencia
for archivo in ["svm", "knn", "arbol", "logistica"]:
    modelo = joblib.load(os.path.join(RUTA_MODELOS, f"modelo_{archivo}.joblib"))
    pred = modelo.predict(x_test.iloc[:5])
    print(archivo, [class_names[int(p)] for p in pred], "- real:",
          [class_names[int(r)] for r in y_test.iloc[:5]])
