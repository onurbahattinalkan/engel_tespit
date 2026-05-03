"""
TEKNOFEST Robotaksi - Model Eğitim Scripti
Kullanım: python scripts/train.py
"""

from ultralytics import YOLO
import torch
import os

# ---------------------------------------------------------------------------
# TODO: [KULLANICI MÜDAHALESİ] Kullanmak istediğiniz YOLO modelini seçin.
# Seçenekler: "yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt",
#             "yolo11n.pt", "yolo11s.pt", "yolo11m.pt"
# Küçük modeller (n/s) hızlı ama daha az doğru; büyük modeller (m/l) daha doğru.
MODEL_WEIGHTS = "yolov8m.pt"

# TODO: [KULLANICI MÜDAHALESİ] data.yaml dosyasının tam yolunu girin.
DATA_YAML = "configs/data.yaml"

# TODO: [KULLANICI MÜDAHALESİ] Eğitim epoch sayısını ayarlayın (önerilen: 100-300).
EPOCHS = 150

# TODO: [KULLANICI MÜDAHALESİ] Batch size: GPU belleğinize göre ayarlayın.
# 8 GB VRAM için 16, 6 GB için 8, 4 GB için 4 önerilir. -1 = otomatik algıla.
BATCH_SIZE = 16

# TODO: [KULLANICI MÜDAHALESİ] Görüntü boyutu (piksel). 640 standart YOLO değeridir.
IMG_SIZE = 640

# TODO: [KULLANICI MÜDAHALESİ] Eğitim sonuçlarının kaydedileceği klasör adı.
PROJECT_NAME = "runs/train"
EXPERIMENT_NAME = "robotaksi_v1"

# TODO: [KULLANICI MÜDAHALESİ] Donanım seçimi: "cuda" (NVIDIA GPU), "mps" (Apple M-chip), "cpu"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ---------------------------------------------------------------------------


def main():
    print(f"[INFO] Kullanilan cihaz: {DEVICE}")
    print(f"[INFO] Model: {MODEL_WEIGHTS}")
    print(f"[INFO] Epoch: {EPOCHS} | Batch: {BATCH_SIZE} | Imaj boyutu: {IMG_SIZE}")

    model = YOLO(MODEL_WEIGHTS)

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMG_SIZE,
        device=DEVICE,
        project=PROJECT_NAME,
        name=EXPERIMENT_NAME,
        patience=30,           # Early stopping: 30 epoch iyileşme olmazsa dur
        save=True,
        save_period=10,        # Her 10 epoch'ta checkpoint kaydet
        cache=False,           # RAM'e cache: büyük veri setleri için False bırakın
        workers=4,             # TODO: [KULLANICI MÜDAHALESİ] CPU çekirdek sayısına göre ayarlayın
        mosaic=1.0,            # Mosaic veri artırımı
        mixup=0.1,
        degrees=10.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.5,
        verbose=True,
    )

    best_model_path = os.path.join(PROJECT_NAME, EXPERIMENT_NAME, "weights", "best.pt")
    print(f"\n[BASARI] Egitim tamamlandi!")
    print(f"[INFO] En iyi model: {best_model_path}")
    return results


if __name__ == "__main__":
    main()
