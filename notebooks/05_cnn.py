"""
Curso: Inteligencia Artificial - IA
Tema: Proyecto Final - Deteccion de regiones enfermas en hojas de cafe
Parte 5: Red Neuronal Convolucional (CNN) con los recortes de las regiones
Universidad del Magdalena - UNIMAG

Integrantes:
- Robert Eloy Gonzalez Cabarcas
- Laura Sofia Perez Hernandez
- Jose Alejandro Rodriguez Rincones
- Esteban Camilo Puello Diaz

La CNN recibe los recortes de 64x64 (los pixeles), no las caracteristicas de OpenCV.
Se parte de la CNN de las clases 7 y 8 (CIFAR-10): Data Augmentation, BatchNormalization,
SpatialDropout2D, Dropout y EarlyStopping. Y va en One-Hot, por eso la perdida es categorical_crossentropy.
"""

# %% Librerias
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import keras
from keras import layers
from keras.callbacks import EarlyStopping

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

# %% Rutas
RUTA_RECORTES = os.path.join("..", "data", "interim", "recortes")
RUTA_PROCESSED = os.path.join("..", "data", "processed")
RUTA_MODELOS = os.path.join("..", "models")
RUTA_REPORTES = os.path.join("..", "reports")
RUTA_FIGURAS = os.path.join(RUTA_REPORTES, "figuras")
os.makedirs(RUTA_MODELOS, exist_ok=True)
os.makedirs(RUTA_FIGURAS, exist_ok=True)

# %% Cargar el DataFrame
# de aqui salen la etiqueta de cada recorte y la division por hoja del notebook 02
df = pd.read_csv(os.path.join(RUTA_PROCESSED, "dataset_regiones.csv"))
print(df.shape)

# %% Nombres de las clases
# mismo orden del One-Hot del notebook 02: columna 0 = lesion, columna 1 = sana
class_names = ["lesion", "sana"]

# %% Funcion para cargar los recortes
def cargar_recortes(tabla):
    imagenes = []
    for archivo, etiqueta in zip(tabla["archivo"], tabla["etiqueta"]):
        img = cv2.imread(os.path.join(RUTA_RECORTES, etiqueta, archivo))
        # OpenCV lee en BGR, se pasa a RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        imagenes.append(img)
    return np.array(imagenes)

# %% Crear datos de entrenamiento y testeo
# la division por hoja viene del notebook 02
train = df[df["conjunto"] == "train"].reset_index(drop=True)
test = df[df["conjunto"] == "test"].reset_index(drop=True)

x_train = cargar_recortes(train)
x_test = cargar_recortes(test)

# Y en One-Hot
y_train = train[["Y_lesion", "Y_sana"]].values.astype("float32")
y_test = test[["Y_lesion", "Y_sana"]].values.astype("float32")

# %% Datos de validacion
# en clase se valida con los datos de testeo; aqui se aparta el 20 % de las hojas de entrenamiento
# (las mismas hojas que en el MLP) para que el testeo solo se use en la evaluacion final
division = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=1)
idx_train, idx_val = next(division.split(x_train, groups=train["hoja"]))

x_val = x_train[idx_val]
y_val = y_train[idx_val]
x_train = x_train[idx_train]
y_train = y_train[idx_train]

# %% Normalizar imagenes
x_train = x_train.astype("float32")/255.0
x_val = x_val.astype("float32")/255.0
x_test = x_test.astype("float32")/255.0

# %% Observar las dimensiones
print("Datos de entrenamiento: ", x_train.shape)
print("Datos de validacion: ", x_val.shape)
print("Datos de testeo: ", x_test.shape)

print("Etiquetas de entrenamiento: ", y_train.shape)
print("Etiquetas de validacion: ", y_val.shape)
print("Etiquetas de testeo: ", y_test.shape)

# %% Visualizar algunos recortes
plt.figure(figsize=(14, 4))
for i, indice in enumerate(np.linspace(0, len(x_train) - 1, 10).astype(int)):
    plt.subplot(1, 10, i + 1)
    plt.imshow(x_train[indice])
    plt.title(class_names[int(np.argmax(y_train[indice]))], fontsize=12)
    plt.axis("off")
plt.tight_layout()
plt.show()

# %% Data Augmentation
# las transformaciones no cambian la etiqueta: una lesion volteada o girada sigue siendo lesion
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomErasing(
        factor=0.2,
        scale=(0.02, 0.2),
        fill_value=0.0 )
    ])

# %% Aquitectura CNN
# la de las clases 7 y 8, con entrada de 64x64x3 y salida de 2 clases
def crear_modelo():
    model = keras.Sequential([
        keras.Input(shape=(64, 64, 3)),

        # Data Augmentation
        data_augmentation,

        # Bloque 1
        layers.Conv2D(32, kernel_size=(3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPool2D(pool_size=(2, 2)),
        layers.SpatialDropout2D(0.1),

        # Bloque 2
        layers.Conv2D(64, kernel_size=(3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPool2D(pool_size=(2, 2)),

        # Bloque 3
        layers.Conv2D(128, kernel_size=(3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPool2D(pool_size=(2, 2)),

        # Aplanamiento
        layers.GlobalAveragePooling2D(),

        # Desarrollo de la MLP
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.2),

        # Salida de la red CNN
        layers.Dense(2, activation="softmax"),
    ])
    return model

# la CNN de la clase 6 (sin Data Augmentation, BatchNormalization ni Dropout) para comparar
def crear_modelo_simple():
    model = keras.Sequential([
        keras.Input(shape=(64, 64, 3)),

        # Bloque 1
        layers.Conv2D(32, kernel_size=(3, 3), padding="same"),
        layers.Activation("relu"),
        layers.MaxPool2D(pool_size=(2, 2)),

        # Bloque 2
        layers.Conv2D(64, kernel_size=(3, 3), padding="same"),
        layers.Activation("relu"),
        layers.MaxPool2D(pool_size=(2, 2)),

        # Bloque 3
        layers.Conv2D(128, kernel_size=(3, 3), padding="same"),
        layers.Activation("relu"),
        layers.MaxPool2D(pool_size=(2, 2)),

        # Aplanamiento
        layers.Flatten(),

        # Desarrollo de la MLP
        layers.Dense(256, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),

        # Salida de la red CNN
        layers.Dense(2, activation="softmax"),
    ])
    return model

# %% Funcion para las pruebas de hiperparametros
# cada prueba cambia una sola cosa y se mide con los datos de validacion
pruebas = []

def probar(grupo, nombre, model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
        )
    history = model.fit(
        x_train,
        y_train,
        epochs=30,
        batch_size=32,
        validation_data=(x_val, y_val),
        verbose=0
        )
    fila = {
        "prueba": grupo,
        "valor": nombre,
        "accuracy_entrenamiento": history.history["accuracy"][-1],
        "accuracy_validacion": history.history["val_accuracy"][-1],
        "mejor_accuracy_validacion": max(history.history["val_accuracy"]),
        "loss_entrenamiento": history.history["loss"][-1],
        "loss_validacion": history.history["val_loss"][-1],
    }
    pruebas.append(fila)
    print(f"{grupo} = {nombre}: accuracy validacion {fila['accuracy_validacion']:0.3f} "
          f"- loss validacion {fila['loss_validacion']:0.3f}")
    return history

# %% Prueba 1: tasa de aprendizaje
# como en la clase 5: con una tasa muy alta el modelo no aprende bien
historias = {}
for lr in [0.1, 0.01, 0.002]:
    keras.utils.set_random_seed(1)
    historias[f"lr = {lr}"] = probar("learning_rate", lr, crear_modelo(), lr)

plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
for nombre, history in historias.items():
    plt.plot(history.history["val_accuracy"], label=nombre)
plt.title("Tasa de aprendizaje - Accuracy de validacion", fontsize=15)
plt.xlabel("Epochs", fontsize=15)
plt.ylabel("accuracy", fontsize=15)
plt.grid()
plt.legend(loc="best", fontsize=12)

plt.subplot(1, 2, 2)
for nombre, history in historias.items():
    plt.plot(history.history["val_loss"], label=nombre)
plt.title("Tasa de aprendizaje - Loss de validacion", fontsize=15)
plt.xlabel("Epochs", fontsize=15)
plt.ylabel("loss", fontsize=15)
plt.yscale("log")
plt.grid()
plt.legend(loc="best", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RUTA_FIGURAS, "cnn_prueba_learning_rate.png"), dpi=120, bbox_inches="tight")
plt.show()

# %% Prueba 2: con y sin regularizacion
keras.utils.set_random_seed(1)
h_sin = probar("regularizacion", "sin", crear_modelo_simple(), 0.002)
h_con = historias["lr = 0.002"]
pruebas.append({**pruebas[2], "prueba": "regularizacion", "valor": "con"})

# sobreajuste: el loss de entrenamiento sigue bajando y el de validacion se estanca o sube
plt.figure(figsize=(14, 6))
for i, (titulo, history) in enumerate([("Sin regularizacion (CNN de la clase 6)", h_sin),
                                       ("Con Data Augmentation, BatchNormalization y Dropout", h_con)]):
    plt.subplot(1, 2, i + 1)
    plt.plot(history.history["loss"], color="red", label="Entrenamiento")
    plt.plot(history.history["val_loss"], color="blue", label="validacion")
    plt.title(titulo, fontsize=15)
    plt.xlabel("Epochs", fontsize=15)
    plt.ylabel("loss", fontsize=15)
    plt.grid()
    plt.legend(loc="best", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RUTA_FIGURAS, "cnn_prueba_regularizacion.png"), dpi=120, bbox_inches="tight")
plt.show()

# %% Tabla de las pruebas
tabla_pruebas = pd.DataFrame(pruebas).round(3)
tabla_pruebas.to_csv(os.path.join(RUTA_REPORTES, "pruebas_cnn.csv"), index=False)
print(tabla_pruebas.to_string(index=False))

# %% Modelo final
keras.utils.set_random_seed(1)
model = crear_modelo()

model.summary()

# %% Compilar el modelo

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.002),
    loss = "categorical_crossentropy",
    metrics = ["accuracy"]
    )

# %% Early stopping
early_stop = EarlyStopping(monitor="val_loss",
    patience=10,
    restore_best_weights=True)

# %% Entrenamiento
history = model.fit(
    x_train,
    y_train,
    epochs=60,
    batch_size=32,
    validation_data=(x_val,y_val),
    callbacks=[early_stop],
    verbose=2
    )

print(history.history.keys())
print("Epocas entrenadas: ", len(history.history["loss"]))

# %% Graficar

plt.figure(figsize=(14,6))
plt.subplot(1,2,1)

plt.plot(history.history["accuracy"],color="red",label="Entrenamiento")
plt.plot(history.history["val_accuracy"],color="blue",label="validacion")
plt.title("Grafica de entrenamiento - Accuracy",fontsize=20)
plt.xlabel("Epochs",fontsize=15)
plt.ylabel("accuracy",fontsize=15)
plt.grid()
plt.tight_layout()
plt.legend(loc="best",fontsize=15)

plt.subplot(1,2,2)

plt.plot(history.history["loss"],color="red",label="Entrenamiento")
plt.plot(history.history["val_loss"],color="blue",label="validacion")
plt.title("Grafica de perdida - loss",fontsize=20)
plt.xlabel("Epochs",fontsize=15)
plt.ylabel("loss",fontsize=15)
plt.grid()
plt.tight_layout()
plt.legend(loc="best",fontsize=15)

plt.savefig(os.path.join(RUTA_FIGURAS, "curvas_cnn.png"), dpi=120, bbox_inches="tight")
plt.show()

# %% Evaluacion
test_loss,test_acc = model.evaluate(x_test,y_test,verbose=0)
print(f"prueba de presicion: {test_acc:0.3f}")

# %% Prediccion
imagenes = 10
indices = np.linspace(0, len(x_test) - 1, imagenes).astype(int)
probs = model.predict(x_test[indices],verbose=0)
preds = np.argmax(probs,axis=1)
confianza = probs.max(axis=1)

# Y esta en One-Hot: la clase real es la columna con el 1
reales = np.argmax(y_test[indices],axis=1)

plt.figure(figsize=(14, 4))
for i, indice in enumerate(indices):
    plt.subplot(1, imagenes, i + 1)
    plt.imshow(x_test[indice])
    plt.title(f"{class_names[int(preds[i])]}\n{confianza[i]:0.2f}", fontsize=12)
    plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(RUTA_FIGURAS, "predicciones_cnn.png"), dpi=120, bbox_inches="tight")
plt.show()

for real,pred,conf in zip (reales,preds,confianza):
    print(f"Real: {class_names[int(real)]} - ",end="")
    print(f"prediccion: {class_names[int(pred)]} - ",end="")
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

plt.title('Matriz de Confusion - CNN', fontsize=20)
plt.ylabel('Clase Real (True)', fontsize=15)
plt.xlabel('Clase Predicha (Predicted)', fontsize=15)
plt.savefig(os.path.join(RUTA_FIGURAS, "matriz_cnn.png"), dpi=120, bbox_inches="tight")
plt.show()

# %% Metricas
# las mismas de los modelos clasicos y del MLP para la tabla comparativa final
print(classification_report(y_true, preds_totales, target_names=class_names, digits=3))

fila = {
    "modelo": "CNN",
    "accuracy": accuracy_score(y_true, preds_totales),
    "precision_lesion": precision_score(y_true, preds_totales, pos_label=0),
    "recall_lesion": recall_score(y_true, preds_totales, pos_label=0),
    "f1_lesion": f1_score(y_true, preds_totales, pos_label=0),
    "f1_macro": f1_score(y_true, preds_totales, average="macro"),
}
tabla = pd.DataFrame([fila]).round(3)
tabla.to_csv(os.path.join(RUTA_REPORTES, "metricas_cnn.csv"), index=False)
print(tabla.to_string(index=False))

# %% Prueba mas exigente: solo regiones candidatas
# los parches de tejido verde (_s) son faciles; aqui solo se evaluan las manchas que encontro OpenCV (_c)
candidatas = test["archivo"].str.contains("_c").values
print("Regiones candidatas en prueba: ", candidatas.sum())
print(f"CNN: accuracy {accuracy_score(y_true[candidatas], preds_totales[candidatas]):0.3f}  "
      f"f1 macro {f1_score(y_true[candidatas], preds_totales[candidatas], average='macro'):0.3f}")

# %% Guardar el modelo
model.save(os.path.join(RUTA_MODELOS, "modelo_cnn.keras"))
print("Guardado: ", "modelo_cnn.keras")

# %% Prueba de carga del modelo guardado
# asi lo usara el script de inferencia: recorte de 64x64 en RGB dividido por 255
modelo_cargado = keras.models.load_model(os.path.join(RUTA_MODELOS, "modelo_cnn.keras"))

probs = modelo_cargado.predict(x_test[:5], verbose=0)
print([class_names[int(p)] for p in np.argmax(probs, axis=1)], "- real:",
      [class_names[int(r)] for r in y_true[:5]])
