"""
Curso: Inteligencia Artificial - IA
Tema: Proyecto Final - Deteccion de regiones enfermas en hojas de cafe
Parte 4: Perceptron Multicapa (MLP) con las caracteristicas de OpenCV
Universidad del Magdalena - UNIMAG

Integrantes:
- Robert Eloy Gonzalez Cabarcas
- Laura Sofia Perez Hernandez
- Jose Alejandro Rodriguez Rincones
- Esteban Camilo Puello Diaz

El MLP recibe las mismas 16 caracteristicas que los modelos clasicos.
Se parte del MLP de clase (MNIST) y se le agregan BatchNormalization, Dropout,
regularizacion L2 y EarlyStopping. Y va en One-Hot, por eso la perdida es categorical_crossentropy.
"""

# %% Librerias
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import keras
from keras import layers
from keras.callbacks import EarlyStopping

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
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

# %% Nombres de las clases
# mismo orden del One-Hot del notebook 02: columna 0 = lesion, columna 1 = sana
class_names = ["lesion", "sana"]

# %% Datos de entrenamiento y de testeo
# la division por hoja viene del notebook 02
train = df[df["conjunto"] == "train"].reset_index(drop=True)
test = df[df["conjunto"] == "test"].reset_index(drop=True)

x_train = train[NOMBRES_X].values.astype("float32")
x_test = test[NOMBRES_X].values.astype("float32")

# Y en One-Hot
y_train = train[["Y_lesion", "Y_sana"]].values.astype("float32")
y_test = test[["Y_lesion", "Y_sana"]].values.astype("float32")

# %% Datos de validacion
# en clase se valida con los datos de testeo; aqui se aparta el 20 % de las hojas de entrenamiento
# para que el testeo solo se use en la evaluacion final, igual que en los modelos clasicos
division = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=1)
idx_train, idx_val = next(division.split(x_train, groups=train["hoja"]))

x_val = x_train[idx_val]
y_val = y_train[idx_val]
x_train = x_train[idx_train]
y_train = y_train[idx_train]

# %% Normalizar
# en las imagenes se divide por 255; aqui cada caracteristica tiene su propia escala,
# por eso se lleva cada columna a media 0 y desviacion 1 (se ajusta solo con entrenamiento)
escalador = StandardScaler()
x_train = escalador.fit_transform(x_train)
x_val = escalador.transform(x_val)
x_test = escalador.transform(x_test)

# el script de inferencia necesita el mismo escalador
joblib.dump(escalador, os.path.join(RUTA_MODELOS, "escalador_mlp.joblib"))

# %% Observar las dimensiones
print("Datos de entrenamiento: ", x_train.shape)
print("Datos de validacion: ", x_val.shape)
print("Datos de testeo: ", x_test.shape)

print("Etiquetas de entrenamiento: ", y_train.shape)
print("Etiquetas de validacion: ", y_val.shape)
print("Etiquetas de testeo: ", y_test.shape)

# %% Crear aquitectura - MLP
def crear_modelo(activacion="relu"):
    model = keras.Sequential([
        keras.Input(shape=(16,)),

        # capa oculta 1
        layers.Dense(64, kernel_regularizer=keras.regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Activation(activacion),
        layers.Dropout(0.2),

        # capa oculta 2
        layers.Dense(32, kernel_regularizer=keras.regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Activation(activacion),
        layers.Dropout(0.2),

        # capa de salida
        layers.Dense(2, activation="softmax")
        ])
    return model

# el mismo MLP sin regularizacion (como el de la clase 2) para comparar
def crear_modelo_simple():
    model = keras.Sequential([
        keras.Input(shape=(16,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(2, activation="softmax")
        ])
    return model

# %% Funciones para las pruebas de hiperparametros
# cada prueba cambia una sola cosa y se mide con los datos de validacion
pruebas = []

def probar(grupo, nombre, model, optimizador):
    model.compile(
        optimizer=optimizador,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
        )
    history = model.fit(
        x_train,
        y_train,
        epochs=60,
        batch_size=32,
        validation_data=(x_val, y_val),
        verbose=0
        )
    fila = {
        "prueba": grupo,
        "valor": nombre,
        "accuracy_entrenamiento": history.history["accuracy"][-1],
        "accuracy_validacion": history.history["val_accuracy"][-1],
        "loss_entrenamiento": history.history["loss"][-1],
        "loss_validacion": history.history["val_loss"][-1],
    }
    pruebas.append(fila)
    print(f"{grupo} = {nombre}: accuracy validacion {fila['accuracy_validacion']:0.3f} "
          f"- loss validacion {fila['loss_validacion']:0.3f}")
    return history

def graficar_pruebas(titulo, historias, archivo):
    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    for nombre, history in historias.items():
        plt.plot(history.history["val_accuracy"], label=nombre)
    plt.title(f"{titulo} - Accuracy de validacion", fontsize=15)
    plt.xlabel("Epochs", fontsize=15)
    plt.ylabel("accuracy", fontsize=15)
    plt.grid()
    plt.legend(loc="best", fontsize=12)

    plt.subplot(1, 2, 2)
    for nombre, history in historias.items():
        plt.plot(history.history["val_loss"], label=nombre)
    plt.title(f"{titulo} - Loss de validacion", fontsize=15)
    plt.xlabel("Epochs", fontsize=15)
    plt.ylabel("loss", fontsize=15)
    plt.yscale("log")
    plt.grid()
    plt.legend(loc="best", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(RUTA_FIGURAS, archivo), dpi=120, bbox_inches="tight")
    plt.show()

# %% Prueba 1: tasa de aprendizaje
# como en la clase 5: con una tasa muy alta el modelo no aprende bien
historias = {}
for lr in [0.1, 0.01, 0.001]:
    keras.utils.set_random_seed(1)
    historias[f"lr = {lr}"] = probar("learning_rate", lr, crear_modelo(),
                                     keras.optimizers.Adam(learning_rate=lr))
graficar_pruebas("Tasa de aprendizaje", historias, "mlp_prueba_learning_rate.png")

# %% Prueba 2: optimizador
historias = {}
for nombre, clase in [("SGD", keras.optimizers.SGD),
                      ("RMSprop", keras.optimizers.RMSprop),
                      ("Adam", keras.optimizers.Adam)]:
    keras.utils.set_random_seed(1)
    historias[nombre] = probar("optimizador", nombre, crear_modelo(), clase(learning_rate=0.001))
graficar_pruebas("Optimizador", historias, "mlp_prueba_optimizador.png")

# %% Prueba 3: funcion de activacion
historias = {}
for activacion in ["relu", "tanh", "sigmoid"]:
    keras.utils.set_random_seed(1)
    historias[activacion] = probar("activacion", activacion, crear_modelo(activacion),
                                   keras.optimizers.Adam(learning_rate=0.001))
graficar_pruebas("Funcion de activacion", historias, "mlp_prueba_activacion.png")

# %% Prueba 4: con y sin regularizacion
keras.utils.set_random_seed(1)
h_sin = probar("regularizacion", "sin", crear_modelo_simple(),
               keras.optimizers.Adam(learning_rate=0.001))
keras.utils.set_random_seed(1)
h_con = probar("regularizacion", "con", crear_modelo(),
               keras.optimizers.Adam(learning_rate=0.001))

# sobreajuste: el loss de entrenamiento sigue bajando y el de validacion se estanca o sube
# (con L2 el loss incluye la penalizacion de los pesos, por eso su valor es mas alto;
# lo que se compara es la forma de las curvas)
plt.figure(figsize=(14, 6))
for i, (titulo, history) in enumerate([("Sin regularizacion", h_sin),
                                       ("Con BatchNormalization, Dropout y L2", h_con)]):
    plt.subplot(1, 2, i + 1)
    plt.plot(history.history["loss"], color="red", label="Entrenamiento")
    plt.plot(history.history["val_loss"], color="blue", label="validacion")
    plt.title(titulo, fontsize=15)
    plt.xlabel("Epochs", fontsize=15)
    plt.ylabel("loss", fontsize=15)
    plt.grid()
    plt.legend(loc="best", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RUTA_FIGURAS, "mlp_prueba_regularizacion.png"), dpi=120, bbox_inches="tight")
plt.show()

# %% Tabla de las pruebas
tabla_pruebas = pd.DataFrame(pruebas).round(3)
tabla_pruebas.to_csv(os.path.join(RUTA_REPORTES, "pruebas_mlp.csv"), index=False)
print(tabla_pruebas.to_string(index=False))

# %% Modelo final
# activacion relu, Adam con learning_rate = 0.001, BatchNormalization, Dropout y L2
keras.utils.set_random_seed(1)
model = crear_modelo("relu")

# %% Compilar el modelo
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
    )

model.summary()

# %% Early stopping
early_stop = EarlyStopping(monitor="val_loss",
    patience=10,
    restore_best_weights=True)

# %% Entrenamiento
history = model.fit(
    x_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_data=(x_val, y_val),
    callbacks=[early_stop],
    verbose=2
    )

print(history.history.keys())
print("Epocas entrenadas: ", len(history.history["loss"]))

# %% Graficar

plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)

plt.plot(history.history["accuracy"], color="red", label="Entrenamiento")
plt.plot(history.history["val_accuracy"], color="blue", label="validacion")
plt.title("Grafica de entrenamiento - Accuracy", fontsize=20)
plt.xlabel("Epochs", fontsize=15)
plt.ylabel("accuracy", fontsize=15)
plt.grid()
plt.tight_layout()
plt.legend(loc="best", fontsize=15)

plt.subplot(1, 2, 2)

plt.plot(history.history["loss"], color="red", label="Entrenamiento")
plt.plot(history.history["val_loss"], color="blue", label="validacion")
plt.title("Grafica de perdida - loss", fontsize=20)
plt.xlabel("Epochs", fontsize=15)
plt.ylabel("loss", fontsize=15)
plt.grid()
plt.tight_layout()
plt.legend(loc="best", fontsize=15)

plt.savefig(os.path.join(RUTA_FIGURAS, "curvas_mlp.png"), dpi=120, bbox_inches="tight")
plt.show()

# %% Evaluacion
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"prueba de presicion: {test_acc:0.3f}")

# %% Prediccion
imagenes = 10
probs = model.predict(x_test[:imagenes], verbose=0)
preds = np.argmax(probs, axis=1)
confianza = probs.max(axis=1)

# Y esta en One-Hot: la clase real es la columna con el 1
reales = np.argmax(y_test[:imagenes], axis=1)

for real, pred, conf in zip(reales, preds, confianza):
    print(f"Real: {class_names[int(real)]} - ", end="")
    print(f"prediccion: {class_names[int(pred)]} - ", end="")
    print(f"Confianza: {conf:0.2f}")

# %% Matriz de confusion

print("\n Predicciones - matriz de confusion...")
probs_totales = model.predict(x_test, verbose=0)
preds_totales = np.argmax(probs_totales, axis=1)

y_true = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true, preds_totales)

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

plt.title('Matriz de Confusion - MLP', fontsize=20)
plt.ylabel('Clase Real (True)', fontsize=15)
plt.xlabel('Clase Predicha (Predicted)', fontsize=15)
plt.savefig(os.path.join(RUTA_FIGURAS, "matriz_mlp.png"), dpi=120, bbox_inches="tight")
plt.show()

# %% Metricas
# las mismas de los modelos clasicos para la tabla comparativa final
print(classification_report(y_true, preds_totales, target_names=class_names, digits=3))

fila = {
    "modelo": "MLP",
    "accuracy": accuracy_score(y_true, preds_totales),
    "precision_lesion": precision_score(y_true, preds_totales, pos_label=0),
    "recall_lesion": recall_score(y_true, preds_totales, pos_label=0),
    "f1_lesion": f1_score(y_true, preds_totales, pos_label=0),
    "f1_macro": f1_score(y_true, preds_totales, average="macro"),
}
tabla = pd.DataFrame([fila]).round(3)
tabla.to_csv(os.path.join(RUTA_REPORTES, "metricas_mlp.csv"), index=False)
print(tabla.to_string(index=False))

# %% Prueba mas exigente: solo regiones candidatas
# los parches de tejido verde (_s) son faciles; aqui solo se evaluan las manchas que encontro OpenCV (_c)
candidatas = test["archivo"].str.contains("_c").values
print("Regiones candidatas en prueba: ", candidatas.sum())
print(f"MLP: accuracy {accuracy_score(y_true[candidatas], preds_totales[candidatas]):0.3f}  "
      f"f1 macro {f1_score(y_true[candidatas], preds_totales[candidatas], average='macro'):0.3f}")

# %% Guardar el modelo
model.save(os.path.join(RUTA_MODELOS, "modelo_mlp.keras"))
print("Guardado: ", "modelo_mlp.keras")

# %% Prueba de carga del modelo guardado
# asi lo usara el script de inferencia: escalador + modelo
escalador_cargado = joblib.load(os.path.join(RUTA_MODELOS, "escalador_mlp.joblib"))
modelo_cargado = keras.models.load_model(os.path.join(RUTA_MODELOS, "modelo_mlp.keras"))

x_nuevo = escalador_cargado.transform(test[NOMBRES_X].values.astype("float32")[:5])
probs = modelo_cargado.predict(x_nuevo, verbose=0)
print([class_names[int(p)] for p in np.argmax(probs, axis=1)], "- real:",
      [class_names[int(r)] for r in y_true[:5]])
