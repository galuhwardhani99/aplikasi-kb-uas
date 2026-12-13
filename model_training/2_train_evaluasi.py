import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

# Konfigurasi Parameter
DATASET_DIR = "dataset_split"
OUTPUT_DIR = "output_model"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16       # Aman untuk RAM 8GB
EPOCHS_BASE = 12      # Tahap 1: Training head classifier
EPOCHS_FINE = 5       # Tahap 2: Fine-tuning lapisan atas MobileNetV2

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Preprocessing & Augmentasi Data
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode="nearest"
)

val_test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "train"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

val_gen = val_test_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "val"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

test_gen = val_test_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "test"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

num_classes = len(train_gen.class_indices)
class_names = [k for k, v in sorted(train_gen.class_indices.items(), key=lambda item: item[1])]

# Simpan labels.txt sesuai urutan indeks output model
labels_path = os.path.join(OUTPUT_DIR, "labels.txt")
with open(labels_path, "w", encoding="utf-8") as f:
    for label in class_names:
        f.write(label + "\n")
print(f"\nFile labels.txt berhasil disimpan ({num_classes} kelas): {class_names}")

# 2. Bangun Arsitektur Transfer Learning MobileNetV2
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
outputs = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=outputs)

callbacks = [
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)
]

# Tahap A: Feature Extraction
print("\n=== Tahap 1: Training Feature Extraction ===")
model.compile(optimizer=Adam(learning_rate=1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
hist1 = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_BASE, callbacks=callbacks)

# Tahap B: Fine-Tuning (buka 30 layer terakhir MobileNetV2)
print("\n=== Tahap 2: Fine-Tuning ===")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(optimizer=Adam(learning_rate=1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
hist2 = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_FINE, callbacks=callbacks)

# Simpan backup model Keras
model.save(os.path.join(OUTPUT_DIR, "model_kematangan_buah.keras"))

# 3. Simpan Grafik Kurva Loss & Akurasi
acc = hist1.history["accuracy"] + hist2.history["accuracy"]
val_acc = hist1.history["val_accuracy"] + hist2.history["val_accuracy"]
loss = hist1.history["loss"] + hist2.history["loss"]
val_loss = hist1.history["val_loss"] + hist2.history["val_loss"]

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label="Training Accuracy")
plt.plot(val_acc, label="Validation Accuracy")
plt.title("Kurva Akurasi Model")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)

plt.subplot(1, 2, 2)
plt.plot(loss, label="Training Loss")
plt.plot(val_loss, label="Validation Loss")
plt.title("Kurva Loss Model")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "kurva_training.png"), dpi=300)
plt.close()

# 4. Evaluasi pada Data Testing (Confusion Matrix, Precision, Recall, Accuracy)
print("\n=== Evaluasi pada Data Testing ===")
test_loss, test_acc = model.evaluate(test_gen)
print(f"Test Accuracy: {test_acc * 100:.2f}% | Test Loss: {test_loss:.4f}\n")

test_gen.reset()
preds = model.predict(test_gen)
y_pred = np.argmax(preds, axis=1)
y_true = test_gen.classes

print("Classification Report (Precision, Recall, F1-Score):")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(max(8, num_classes), max(6, int(num_classes * 0.8))))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix - Data Testing")
plt.xlabel("Prediksi Model")
plt.ylabel("Label Sebenarnya")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
plt.close()

# 5. Konversi ke TensorFlow Lite (.tflite)
print("\n=== Mengonversi Model ke TFLite ===")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

tflite_path = os.path.join(OUTPUT_DIR, "model_kematangan_buah.tflite")
with open(tflite_path, "wb") as f:
    f.write(tflite_model)

print(f"\nSelesai! Semua output tersimpan di folder '{OUTPUT_DIR}/':")
print("1. model_kematangan_buah.tflite  --> Copy ke Android assets/")
print("2. labels.txt                    --> Copy ke Android assets/")
print("3. kurva_training.png            --> Lampirkan di laporan UAS")
print("4. confusion_matrix.png          --> Lampirkan di laporan UAS")