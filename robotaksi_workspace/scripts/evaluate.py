"""
TEKNOFEST Robotaksi - Model Değerlendirme ve Metrik Analiz Scripti
Kullanım: python scripts/evaluate.py
"""

from ultralytics import YOLO
import torch
import json
import os

# ---------------------------------------------------------------------------
# TODO: [KULLANICI MÜDAHALESİ] Değerlendirmek istediğiniz eğitilmiş modelin yolunu girin.
# Örnek: "runs/train/robotaksi_v1/weights/best.pt"
MODEL_PATH = "runs/train/robotaksi_v1/weights/best.pt"

# TODO: [KULLANICI MÜDAHALESİ] data.yaml dosyasının tam yolunu girin.
DATA_YAML = "configs/data.yaml"

# TODO: [KULLANICI MÜDAHALESİ] Görüntü boyutu (eğitimde kullandığınız değerle aynı olmalı).
IMG_SIZE = 640

# TODO: [KULLANICI MÜDAHALESİ] Confidence threshold (güven eşiği): 0.0 - 1.0 arası.
CONF_THRESHOLD = 0.25

# TODO: [KULLANICI MÜDAHALESİ] IoU threshold (NMS için): 0.0 - 1.0 arası.
IOU_THRESHOLD = 0.6

# TODO: [KULLANICI MÜDAHALESİ] Donanım seçimi.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# TODO: [KULLANICI MÜDAHALESİ] Değerlendirme sonuçlarının kaydedileceği klasör.
SAVE_DIR = "runs/evaluate"
# ---------------------------------------------------------------------------


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"[HATA] Model dosyasi bulunamadi: {MODEL_PATH}")
        print("[BILGI] Once scripts/train.py calistirarak modeli egitin.")
        return

    print(f"[INFO] Model yukleniyor: {MODEL_PATH}")
    print(f"[INFO] Kullanilan cihaz: {DEVICE}")
    model = YOLO(MODEL_PATH)

    print("\n[INFO] Validasyon basliyor...")
    metrics = model.val(
        data=DATA_YAML,
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        device=DEVICE,
        project=SAVE_DIR,
        name="results",
        save_json=True,
        plots=True,
        verbose=True,
    )

    print("\n" + "=" * 50)
    print("  DEGERLENDIRME SONUCLARI")
    print("=" * 50)
    print(f"  mAP@50       : {metrics.box.map50:.4f}")
    print(f"  mAP@50-95    : {metrics.box.map:.4f}")
    print(f"  Precision    : {metrics.box.mp:.4f}")
    print(f"  Recall       : {metrics.box.mr:.4f}")
    print("=" * 50)

    results_dict = {
        "model": MODEL_PATH,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
    }

    results_path = os.path.join(SAVE_DIR, "results", "metrics_summary.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)

    print(f"\n[BASARI] Metrikler kaydedildi: {results_path}")


if __name__ == "__main__":
    main()
