"""
TEKNOFEST Robotaksi - Model Dışa Aktarma Scripti (TensorRT / ONNX)
Kullanım: python scripts/export_model.py

NOT: TensorRT dışa aktarımı için NVIDIA GPU ve TensorRT kurulu olmalıdır.
     TensorRT kurulumu: https://docs.nvidia.com/deeplearning/tensorrt/install-guide/
"""

from ultralytics import YOLO
import torch
import os

# ---------------------------------------------------------------------------
# TODO: [KULLANICI MÜDAHALESİ] Dışa aktarılacak eğitilmiş modelin yolunu girin.
MODEL_PATH = "runs/train/robotaksi_v1/weights/best.pt"

# TODO: [KULLANICI MÜDAHALESİ] Dışa aktarma formatını seçin:
# "engine"  -> TensorRT (.engine) - NVIDIA GPU'da en yüksek performans
# "onnx"    -> ONNX (.onnx)       - Platformlar arası uyumluluk
# "tflite"  -> TFLite (.tflite)   - Gömülü sistemler / Jetson Nano
EXPORT_FORMAT = "engine"

# TODO: [KULLANICI MÜDAHALESİ] Görüntü boyutu (eğitimde kullandığınız değerle aynı olmalı).
IMG_SIZE = 640

# TODO: [KULLANICI MÜDAHALESİ] Batch size (TensorRT için genellikle 1 kullanılır).
BATCH_SIZE = 1

# TODO: [KULLANICI MÜDAHALESİ] FP16 (yarı hassasiyet) - GPU belleği tasarrufu sağlar.
# TensorRT ile FP16 genellikle %30-50 hız artışı sağlar.
HALF_PRECISION = True

# TODO: [KULLANICI MÜDAHALESİ] TensorRT için workspace boyutu (GB cinsinden).
# Jetson Nano: 1, Jetson Xavier: 4, RTX serisi: 8+
WORKSPACE_GB = 4

# TODO: [KULLANICI MÜDAHALESİ] Donanım seçimi.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ---------------------------------------------------------------------------


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"[HATA] Model dosyasi bulunamadi: {MODEL_PATH}")
        print("[BILGI] Once scripts/train.py calistirarak modeli egitin.")
        return

    if EXPORT_FORMAT == "engine" and DEVICE == "cpu":
        print("[UYARI] TensorRT disa aktarimi icin NVIDIA GPU gereklidir!")
        print("[BILGI] Alternatif olarak EXPORT_FORMAT = 'onnx' kullanabilirsiniz.")
        return

    print(f"[INFO] Model yukleniyor: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    print(f"\n[INFO] Disa aktarma basliyor...")
    print(f"[INFO] Format: {EXPORT_FORMAT.upper()} | Imaj boyutu: {IMG_SIZE} | FP16: {HALF_PRECISION}")

    export_kwargs = {
        "format": EXPORT_FORMAT,
        "imgsz": IMG_SIZE,
        "batch": BATCH_SIZE,
        "half": HALF_PRECISION,
        "device": DEVICE,
        "simplify": True,
    }

    if EXPORT_FORMAT == "engine":
        export_kwargs["workspace"] = WORKSPACE_GB

    exported_path = model.export(**export_kwargs)

    print(f"\n[BASARI] Model basariyla disa aktarildi!")
    print(f"[INFO] Dosya yolu: {exported_path}")
    print(f"\n[KULLANIM] Disa aktarilan modeli kullanmak icin:")
    print(f"  model = YOLO('{exported_path}')")
    print(f"  results = model.predict(source='goruntu.jpg', conf=0.25)")


if __name__ == "__main__":
    main()
