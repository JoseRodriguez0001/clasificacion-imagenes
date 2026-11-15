# Proyecto final IA (ML + Vision por computador) - contexto acumulado

## Datos clave
- Entrega y defensa: sabado 21 de noviembre de 2026 (manana). Grupo de 4.
- Requisitos: dataset >= 2 clases, extraccion de caracteristicas con OpenCV -> DataFrame X/Y (Pandas, One-Hot), 4 modelos clasicos independientes (sin ensambles; Random Forest/boosting son ensambles), MLP y CNN (Keras) con ajuste de hiperparametros, regularizacion, Dropout y BatchNormalization, matriz de confusion por modelo, modelos guardados (.joblib y .keras/.h5), script de inferencia para que el profesor cargue una imagen y vea clase + region (ROI).

## Dataset recibido (8 nov 2026)
- ZIP "Disease and pest in coffee leaves" (473 MB), extraido en Documentos\Disease and pest in coffee leaves\...\Hoja (4 carpetas anidadas).
- Solo 196 imagenes de una clase: bicho_mineiro (minador). Faltan numeros (1, 10-14, 100-148, 193-197, 225). Sin division train/test.
- Fotos ~2576x1449, ~2.4 MB, una hoja sobre fondo blanco uniforme: segmentacion con OpenCV facil.
- PENDIENTE: preguntar al profesor por la(s) otra(s) clase(s) o si se clasifican regiones (lesion vs tejido sano). Probablemente subconjunto de BRACOL.

## Videos del profesor (Campus Virtual, pluginfile, se ven con sesion iniciada)

### Serie MLP (MNIST)
- Clase - 1 Red_neuronal (39 min): solo diapositivas. Que es una red neuronal, neurona biologica vs artificial y = f(w.x + b), ejemplo numerico con ReLU, forward pass, funcion de perdida (entropia cruzada, min L(theta)), backpropagation, herramientas contra sobreajuste (mas datos, Dropout, L2, early stopping, data augmentation, modelo mas simple), MNIST.
- Clase - 2 Aquitectura en python (29 min): Spyder. mnist.load_data, /255.0, imshow, Sequential: Input(28,28) -> Flatten -> Dense128 relu -> (Dense64 comentada) -> Dense10 softmax; compile optimizer="adam", sparse_categorical_crossentropy, accuracy; summary.
- Clase - 3 Red_neuronal en python (15 min): fit epochs=20, batch_size=512, validation_data; curvas accuracy y loss (subplot 1,2); evaluate e imprime "prueba de presicion".
- Clase - 4 Red Neuronal python (14 min): seccion "Ingresar los numeros": muestra imagenes de test, model.predict, np.argmax(axis=1), imprime real / pred / conf.
- Codigo: claude/proyecto-final/MLP_profesor_reconstruido.py

### Serie CNN (CIFAR-10)
- Clase 1 - CNN Introduccion (40 min): solo diapositivas. MLP aplana la imagen y pierde geometria; RGB; convolucion paso a paso; stride, padding, max pooling; arquitectura MNIST 2 bloques (32 y 64 filtros) -> Flatten 1600 -> Dense128 -> Softmax; VGG; CIFAR-10.
- Clase 2 - CNN Introduccion (18 min): diapositivas. CIFAR-10: 3 bloques Conv3x3 same + MaxPool (32/64/128) -> Flatten 2048 -> Dense128, Dropout0.2, Dense64, Dense10 softmax.
- Clase 3 - CNN Arquitectura (34 min): CODE_1.py en vivo: Conv2D + Activation separada + MaxPool2D; MLP 128/Dropout0.2/64/32/16; summary.
- Clase 4 - Entrenamiento y softmax (14 min): softmax paso a paso; Adam lr=0.1, sparse_categorical_crossentropy; fit epochs=30, batch 128.
- Clase 5 - Graficos 1 (12 min): lr 0.1 -> 0.001; graficas accuracy/loss; sobreajuste.
- Clase 6 - Graficos 2 (20 min): MLP 256/128/64, 15 epocas (batch ~512 deducido), evaluate, prediccion Real/prediccion/Confianza. ~72% val.
- Clase 7 - Data Augmentation, Batch y Early_stopping (26 min): diapositivas + codigo. data_augmentation = Sequential(RandomFlip("horizontal"), RandomRotation(0.1), RandomZoom(0.1), RandomErasing(factor=0.2, scale=(0.02,0.2), fill_value=0.0)) como primera capa del modelo; BatchNormalization entre Conv2D y Activation (formula: media y varianza del lote, normalizar, escalar gamma y desplazar beta); Dropout estandar solo en capas densas vs SpatialDropout2D (apaga canales completos) en capas convolucionales; final: SpatialDropout2D(0.1) solo en bloque 1; GlobalAveragePooling2D en vez de Flatten; Dense256 + BatchNorm + Dropout0.2; Adam lr=0.002; EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True); fit epochs=30, batch_size=256, callbacks=[early_stop].
- Clase 8 - Matriz de Confusion (9 min): diapositivas "evaluar mas alla de accuracy" (que clases se confunden, errores por clase, curvas). Codigo: model.predict sobre todo x_test, argmax, confusion_matrix de sklearn, sns.heatmap(annot=True, fmt='d', cmap='Blues', xticklabels/yticklabels=class_names), titulos "Clase Real (True)" / "Clase Predicha (Predicted)".
- Codigo: claude/proyecto-final/CODE_1_profesor_reconstruido.py (version clase 6) y CNN_profesor_clase7_8_reconstruido.py (version final clases 7-8).

## Implicaciones
- Seguir su plantilla y estilo (# %%, comentarios cortos sin tildes, Activation separada, nombres de celdas).
- La CNN del proyecto debe partir de la version clases 7-8: ya trae BatchNormalization, Dropout, SpatialDropout2D, data augmentation y early stopping, que son justo los requisitos de regularizacion del proyecto.
- El MLP del proyecto puede seguir la estructura de la serie MLP (Flatten + Dense + softmax).
- Matriz de confusion con su mismo codigo (sklearn + seaborn) para los 6 modelos.
- Si se usa One-Hot en Y para Keras -> categorical_crossentropy (el usa sparse con enteros).
- Data augmentation: RandomFlip horizontal tiene sentido en hojas (la etiqueta no cambia).
