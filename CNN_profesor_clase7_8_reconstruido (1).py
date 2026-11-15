# Reconstruccion del CODE_1.py del profesor en su version de las clases 7 y 8 (CIFAR-10)
# Data Augmentation, BatchNormalization, SpatialDropout2D, EarlyStopping y matriz de confusion.
# Transcrito de los videos del Campus Virtual. La celda de data_augmentation y early_stop
# se tomo de las diapositivas de la clase 7 (en el editor no se alcanzo a ver esa parte).

# %% Librerias
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers
from keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix
import seaborn as sns

# %% Crear datos de entrenamiento y testeo
(x_train,y_train),(x_test,y_test) = keras.datasets.cifar10.load_data()

# %% Nombres de las clases
class_names = [
    "Avion",
    "Automovil",
    "Pajaro",
    "Gato",
    "Ciervo",
    "Perro",
    "Rana",
    "Caballo",
    "Barco",
    "Camion"
    ]

# %% Normalizar imagenes
x_train = x_train.astype("float32")/255.0
x_test = x_test.astype("float32")/255.0

y_train = y_train.squeeze()
y_test = y_test.squeeze()
# %% Observar las dimensiones
print("Datos de entrenamiento: ", x_train.shape)
print("Datos de testo: ", x_test.shape)

print("Etiquetas de entrenamiento: ", y_train.shape)
print("Etiquetas de testeo: ", y_test.shape)

# %% Data Augmentation (diapositiva clase 7)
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
model = keras.Sequential([
    keras.Input(shape=(32, 32, 3)),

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
    #layers.SpatialDropout2D(0.1),

    # Bloque 3
    layers.Conv2D(128, kernel_size=(3, 3), padding="same"),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPool2D(pool_size=(2, 2)),
    #layers.SpatialDropout2D(0.2),

    # Aplanamiento
    #layers.Flatten(),
    layers.GlobalAveragePooling2D(),

    # Desarrollo de la MLP
    layers.Dense(256, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.2),

    # Salida de la red CNN
    layers.Dense(10, activation="softmax"),
])

model.summary()

# %% Compilar el modelo

model.compile(

    # anterior leraning_rate de 0.1
    optimizer=keras.optimizers.Adam(learning_rate=0.002),
    loss = "sparse_categorical_crossentropy",
    metrics = ["accuracy"]
    )

# %% Early stopping (diapositiva clase 7)
early_stop = EarlyStopping(monitor="val_loss",
    patience=10,
    restore_best_weights=True)

# %% Entrenamiento
history = model.fit(
    x_train,
    y_train,
    epochs=30,
    batch_size=256,
    validation_data=(x_test,y_test),
    callbacks=[early_stop],
    verbose=1
    )

print(history.history.keys())

# %% Graficar

plt.figure(figsize=(10,8))
plt.subplot(1,2,1)

plt.plot(history.history["accuracy"],color="red",label="Entrenamiento")
plt.plot(history.history["val_accuracy"],color="blue",label="validacion")
plt.title("Grafica de entrenamiento - Accuracy",fontsize=20)
plt.xlabel("Epochs",fontsize=15)
plt.ylabel("accuracy",fontsize=15)
plt.grid()
plt.tight_layout()
plt.legend(loc="best",fontsize=20)

plt.subplot(1,2,2)

plt.plot(history.history["loss"],color="red",label="Entrenamiento")
plt.plot(history.history["val_loss"],color="blue",label="validacion")
plt.title("Grafica de perdida - loss",fontsize=20)
plt.xlabel("Epochs",fontsize=15)
plt.ylabel("loss",fontsize=15)
plt.grid()
plt.tight_layout()
plt.legend(loc="best",fontsize=20)

plt.show()

# %% Evaluacion
test_loss,test_acc = model.evaluate(x_test,y_test)
# %% Prediccion
imagenes = 30
probs = model.predict(x_test[:imagenes],verbose=0)
preds = np.argmax(probs,axis=1)
confianza = probs.max(axis=1)

for real,pred,conf in zip (y_test[:imagenes],preds,confianza):
    print(f"Real: {class_names[int(real)]} - ",end="")
    print(f"prediccion: {class_names[int(pred)]} - ",end="")
    print(f"Confianza: {conf:0.2f}")


# %% Matriz de confusion

print("\n Predicciones - matriz de confusión...")
probs_totales = model.predict(x_test, verbose=0)
preds_totales = np.argmax(probs_totales, axis=1)

# se realiza una copia
y_true = y_test

cm = confusion_matrix(y_true, preds_totales)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title('Matriz de Confusión - CIFAR-10')
plt.ylabel('Clase Real (True)')
plt.xlabel('Clase Predicha (Predicted)')
plt.show()
