# Aplikasi Deteksi Tingkat Kematangan Buah Real-Time (CNN & TensorFlow Lite)

Aplikasi Android berbasis **Convolutional Neural Network (CNN)** dan **TensorFlow Lite** untuk mendeteksi jenis buah serta tingkat kematangannya (**Mentah**, **Matang**, **Busuk**) secara *real-time* melalui kamera maupun unggahan foto dari galeri. Aplikasi ini dilengkapi fitur **umpan balik suara otomatis (Text-to-Speech Bahasa Indonesia)** dengan tombol kontrol khusus untuk membantu pengguna lansia dan tunanetra saat memilih buah di supermarket.

---

## Fitur Utama
1. **Deteksi Kamera Real-Time:** Mengidentifikasi buah dan persentase akurasi secara langsung menggunakan CameraX dan model TFLite.
2. **Aksesibilitas Suara (TTS Bahasa Indonesia):** Tombol terpisah **Start Suara** (hijau) dan **Stop Suara** (merah) yang membacakan nama buah, status kematangan, serta tingkat akurasi.
3. **Upload Foto Galeri & Simpan Hasil Kamera:** Mendukung analisis gambar dari galeri maupun menyimpan tangkapan kamera beserta label deteksinya ke galeri HP (`Pictures/DeteksiBuah`).
4. **Daftar Buah Terdeteksi:** Menampilkan seluruh katalog buah dan status kematangan yang didukung langsung dari header aplikasi.

---

## Kelas Deteksi (8 Jenis Buah × 3 Tingkat Kematangan = 24 Kelas)
* **Apel (*Apple*):** Mentah, Matang, Busuk
* **Pisang (*Banana*):** Mentah, Matang, Busuk
* **Anggur (*Grape*):** Mentah, Matang, Busuk
* **Jambu Biji (*Guava*):** Mentah, Matang, Busuk
* **Mangga (*Mango*):** Mentah, Matang, Busuk
* **Jeruk (*Orange*):** Mentah, Matang, Busuk
* **Delima (*Pomegranate*):** Mentah, Matang, Busuk
* **Stroberi (*Strawberry*):** Mentah, Matang, Busuk

---

## Sumber Dataset
Dataset citra buah yang digunakan pada pelatihan model ini bersumber dari repositori publik berikut:
1. **Fruit Ripeness Dataset (Kaggle):** https://www.kaggle.com/datasets/dudinurdiyansah/fruit-ripeness-dataset
2. **Fruit Ripeness Dataset (Mendeley Data v2):** https://data.mendeley.com/datasets/x6bcr3fkj5/2
3. **Mango Ripening Stage Classification (Kaggle):** https://www.kaggle.com/datasets/srabon00/mango-ripening-stage-classification?select=Ripe
4. **Fruits and Vegetables Dataset (Kaggle):** https://www.kaggle.com/datasets/muhriddinmuxiddinov/fruits-and-vegetables-dataset
5. **Fruit Quality & Ripeness Dataset (Mendeley Data v3):** https://data.mendeley.com/datasets/y3649cmgg6/3

---

## Struktur Repository
* `model_training/` — Skrip Python untuk pembagian dataset (*split*), pelatihan model CNN, evaluasi (*confusion matrix* & kurva pelatihan), serta ekspor ke `.tflite`.
* `app/` — Kode sumber aplikasi Android (Kotlin, XML, CameraX, TensorFlow Lite Interpreter, dan Text-to-Speech).

---

## Cara Menjalankan Proyek
### A. Pelatihan Model (Python)
1. Instal dependensi: `pip install tensorflow pillow matplotlib scikit-learn numpy`
2. Jalankan `python 1_split_dataset.py` untuk membagi dataset ke folder `train`, `val`, dan `test`.
3. Jalankan `python 2_train_evaluasi.py` untuk melatih model dan menghasilkan `model_kematangan_buah.tflite` serta `labels.txt`.

### B. Aplikasi Android (Android Studio)
1. Buka folder `android-app/` menggunakan Android Studio.
2. Pastikan file `model_kematangan_buah.tflite` dan `labels.txt` berada di `app/src/main/assets/`.
3. Klik **Run** untuk memasang aplikasi ke perangkat Android (minimal Android 10).