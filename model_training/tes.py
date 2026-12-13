import os
import tkinter as tk
from tkinter import filedialog
import numpy as np
from PIL import Image
import tensorflow as tf
import matplotlib.pyplot as plt

MODEL_PATH = "output_model/model_kematangan_buah.tflite"
LABELS_PATH = "output_model/labels.txt"

# 1. Muat daftar label
with open(LABELS_PATH, "r", encoding="utf-8") as f:
    labels = [line.strip() for line in f if line.strip()]

# 2. Muat model TFLite
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_shape = input_details[0]["shape"]
height, width = input_shape[1], input_shape[2]
num_classes = output_details[0]["shape"][1]

print(f"Model berhasil dimuat!")
print(f"Ukuran input : {width}x{height}")
print(f"Jumlah kelas : {num_classes} kelas (Labels: {len(labels)} baris)\n")

# 3. Pilih gambar mangga lewat jendela File Explorer
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)

file_paths = filedialog.askopenfilenames(
    title="Pilih Gambar Mangga untuk Dites (Bisa Pilih Banyak)",
    filetypes=[("File Gambar", "*.jpg *.jpeg *.png *.bmp *.webp")]
)

if not file_paths:
    print("Tidak ada gambar yang dipilih.")
    exit()

# 4. Prediksi setiap gambar yang dipilih
cols = min(len(file_paths), 3)
rows = (len(file_paths) + cols - 1) // cols
plt.figure(figsize=(5 * cols, 4.5 * rows))

for idx, path in enumerate(file_paths):
    img = Image.open(path).convert("RGB")
    img_resized = img.resize((width, height))

    # Preprocessing sama persis seperti TFLiteClassifier.kt di Android
    input_data = np.array(img_resized, dtype=np.float32) / 255.0
    input_data = np.expand_dims(input_data, axis=0)

    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()

    scores = interpreter.get_tensor(output_details[0]["index"])[0]
    top3_idx = np.argsort(scores)[::-1][:3]

    top1_label = labels[top3_idx[0]] if top3_idx[0] < len(labels) else f"Kelas #{top3_idx[0]}"
    top1_conf = scores[top3_idx[0]] * 100

    print(f"File: {os.path.basename(path)}")
    for rank, i in enumerate(top3_idx, start=1):
        lbl = labels[i] if i < len(labels) else f"Kelas #{i}"
        print(f"  {rank}. {lbl:<20} : {scores[i]*100:.2f}%")
    print("-" * 45)

    plt.subplot(rows, cols, idx + 1)
    plt.imshow(img)
    plt.title(f"{top1_label}\n({top1_conf:.1f}%)", fontsize=11, fontweight="bold")
    plt.axis("off")

plt.tight_layout()
plt.show()