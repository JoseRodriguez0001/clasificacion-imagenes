# Reconstruccion del codigo MLP que el profesor escribe en "Clase - 2", "Clase - 3" y "Clase - 4" (MNIST)
# Transcrito de los videos del Campus Virtual.

# %% Librerias
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers

# %% Datos de entrenamiento y de testeo
(x_train,y_train),(x_test,y_test) = keras.datasets.mnist.load_data()

# %% Normalizar
x_train = x_train.astype("float32")/255.0
x_test = x_test.astype("float32")/255.0
print(x_train.shape,y_train.shape)
print(x_test.shape,y_test.shape)

# %% Visualizar un numero
indice = 18
plt.figure(figsize=(10,8))
plt.imshow(x_train[indice],cmap="gray")
plt.title(f"numero real: {y_train[indice]}")
plt.axis("off")
plt.show()
# %% Crear aquitectura - NN

model = keras.Sequential([
    keras.Input(shape=(28,28)),
    # aplanamiento de la imagen pasa de matriz a vector
    layers.Flatten(),
    # capa oculta
    layers.Dense(128,activation="relu"),
    #layers.Dense(64,activation="relu"),
    #capa de salida
    layers.Dense(10,activation="softmax")
    ])

# %% Compilacion
model.compile(
    optimizer="adam",
    loss = "sparse_categorical_crossentropy",
    metrics=["accuracy"]
    )

model.summary()

# %% etapa de entrenamiento
history = model.fit(
    x_train,
    y_train,
    epochs=20,
    batch_size=512,
    validation_data=(x_test,y_test)
    )

# %% Curvas de validacion y de entrenamiento
plt.figure(figsize=(10,8))
plt.subplot(1,2,1)
plt.plot(history.history["accuracy"],label="entrenamiento")
plt.plot(history.history["val_accuracy"],label="validacion")
plt.title("Evolucion de la presicion")
plt.xlabel("epocas")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()

# perdida
plt.subplot(1,2,2)
plt.plot(history.history["loss"],label="entrenamiento")
plt.plot(history.history["val_loss"],label="validacion")
plt.title("Evolucion de la perdida")
plt.xlabel("epocas")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()
# %% Evaluar el modelo
test_loss,test_acc = model.evaluate(x_test,y_test,verbose=0)
print(f"prueba de presicion: {test_acc:0.3f}")
# %% Ingresar los numeros

imagenes = 10
plt.figure(figsize=(10,8))
for i in range(imagenes):
    plt.imshow(x_test[i],cmap="gray")
    plt.axis("off")
    plt.show()

# generar las probabilidades
probs = model.predict(x_test[:imagenes])

# buscamos el indice maximo a lo largo de la columna
preds = np.argmax(probs,axis=1)

for real,pred,conf in zip (y_test[:imagenes],preds,probs.max(axis=1)):
    print(f"real = {real} pred = {pred} conf = {conf:0.2f}")
