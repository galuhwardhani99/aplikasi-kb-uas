import tensorflow as tf

model = tf.keras.models.load_model("output_model/model_kematangan_buah.keras")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("output_model/model_kematangan_buah.tflite", "wb") as f:
    f.write(tflite_model)

print("Berhasil! File model_kematangan_buah.tflite sudah diperbarui.")