import math
import os
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_PATH = "output_model/model_kematangan_buah.tflite"
LABELS_PATH = "output_model/labels.txt"
CONFIDENCE_THRESHOLD = 70.0  # Batas minimal keyakinan (%)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    labels = [line.strip() for line in f.readlines() if line.strip()]

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def predict_image(image_path):
    # Simpan gambar asli untuk ditampilkan agar tajam, resize salinannya untuk model
    img_orig = Image.open(image_path).convert("RGB")
    img_resized = img_orig.resize((224, 224))
    input_data = np.expand_dims(np.array(img_resized, dtype=np.float32) / 255.0, axis=0)

    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()

    output_data = interpreter.get_tensor(output_details[0]["index"])[0]
    best_idx = int(np.argmax(output_data))
    confidence = float(output_data[best_idx]) * 100.0
    predicted_label = labels[best_idx]
    is_valid = confidence >= CONFIDENCE_THRESHOLD

    print(f"File       : {os.path.basename(image_path)}")
    if is_valid:
        print(f"Prediksi   : {predicted_label}")
        print(f"Confidence : {confidence:.2f}% (VALID)")
    else:
        print(f"Prediksi   : {predicted_label} (Ragu-ragu - Confidence < {CONFIDENCE_THRESHOLD}%)")
        print(f"Confidence : {confidence:.2f}% -> Sarankan ambil ulang foto dengan cahaya cukup")
    print("-" * 50)

    return img_orig, os.path.basename(image_path), predicted_label, confidence, is_valid

def show_results_figure(results):
    n = len(results)
    cols = min(n, 3)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5.2 * rows))
    fig.canvas.manager.set_window_title("Hasil Pengujian Citra Baru (TFLite)")
    axes_flat = np.atleast_1d(axes).flatten()

    for idx, (img, fname, label, conf, is_valid) in enumerate(results):
        ax = axes_flat[idx]
        ax.imshow(img)
        ax.axis("off")

        status = "VALID" if is_valid else "RAGU-RAGU"
        title_color = "green" if is_valid else "red"
        ax.set_title(
            f"File: {fname}\nPrediksi: {label}\nConfidence: {conf:.2f}% ({status})",
            fontsize=11,
            fontweight="bold",
            color=title_color,
            pad=10
        )

    # Sembunyikan slot subplot kosong jika jumlah gambar tidak pas kelipatan kolom
    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    file_paths = filedialog.askopenfilenames(
        title="Pilih Gambar Buah untuk Diuji (Bisa Pilih Banyak)",
        filetypes=[("File Gambar", "*.jpg *.jpeg *.png *.bmp *.webp")]
    )

    if not file_paths:
        print("Tidak ada gambar yang dipilih.")
    else:
        print("\n=== HASIL PENGUJIAN CITRA BARU (TFLITE) ===\n")
        results = [predict_image(path) for path in file_paths]
        show_results_figure(results)