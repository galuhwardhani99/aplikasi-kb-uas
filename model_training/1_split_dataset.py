import os
import shutil
from PIL import Image
from sklearn.model_selection import train_test_split

SOURCE_DIR = "dataset_mentah"
OUTPUT_DIR = "dataset_split"
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def clean_and_split():
    if not os.path.exists(SOURCE_DIR):
        print(f"Folder '{SOURCE_DIR}/' tidak ditemukan! Buat folder tersebut dan isi dengan subfolder kelas.")
        return

    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)

    classes = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]
    if not classes:
        print(f"Tidak ada subfolder kelas di dalam '{SOURCE_DIR}/'!")
        return

    print(f"Ditemukan {len(classes)} kelas: {sorted(classes)}\n")

    for cls in sorted(classes):
        cls_path = os.path.join(SOURCE_DIR, cls)
        valid_images = []

        # Cek integritas gambar agar tidak error saat training
        for fname in os.listdir(cls_path):
            if fname.lower().endswith(VALID_EXT):
                fpath = os.path.join(cls_path, fname)
                try:
                    with Image.open(fpath) as img:
                        img.verify()
                    valid_images.append(fpath)
                except Exception:
                    print(f"[SKIP] File rusak diabaikan: {fpath}")

        if len(valid_images) < 5:
            print(f"[WARNING] Kelas '{cls}' hanya memiliki {len(valid_images)} gambar valid (minimal 5 gambar). Dilewati.")
            continue

        # Split 70% Train, 15% Val, 15% Test
        train_files, temp_files = train_test_split(valid_images, test_size=0.30, random_state=42)
        val_files, test_files = train_test_split(temp_files, test_size=0.50, random_state=42)

        splits = {"train": train_files, "val": val_files, "test": test_files}
        for split_name, files in splits.items():
            dest_dir = os.path.join(OUTPUT_DIR, split_name, cls)
            os.makedirs(dest_dir, exist_ok=True)
            for idx, src_file in enumerate(files):
                dest_file = os.path.join(dest_dir, f"{cls}_{idx:04d}.jpg")
                with Image.open(src_file) as img:
                    img.convert("RGB").save(dest_file, "JPEG", quality=95)

        print(f"Kelas '{cls}': Total={len(valid_images)} | Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}")

    print("\nSelesai! Dataset siap digunakan untuk training.")

if __name__ == "__main__":
    clean_and_split()