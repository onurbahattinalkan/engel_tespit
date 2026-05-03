# TEKNOFEST Robotaksi - Engel Tespiti Workspace Kullanım Kılavuzu

## Genel Bakış

Bu workspace, TEKNOFEST Robotaksi yarışması için YOLO tabanlı (YOLOv8 / YOLOv11) bir
engel tespiti modelinin eğitimi, değerlendirilmesi ve TensorRT'ye aktarılması için
hazırlanmıştır.

---

## Klasör Yapısı

```
robotaksi_workspace/
├── datasets/
│   ├── raw_data/                  <- Ham veri setleri (dokunmayın)
│   │   ├── duba_1_teknofest/      <- [MEVCUT] 1302 görüntü, polygon format
│   │   └── duba_2_teknofest/      <- [MEVCUT] 3028 görüntü, bbox format
│   └── robotaksi_yolo/            <- Eğitime hazır birleşik veri seti
│       ├── images/train/          <- 3702 görüntü
│       ├── images/val/            <- 630 görüntü
│       ├── labels/train/          <- 3702 etiket
│       └── labels/val/            <- 630 etiket
├── scripts/
│   ├── train.py                   <- Eğitim scripti
│   ├── evaluate.py                <- Değerlendirme scripti
│   └── export_model.py            <- TensorRT/ONNX dışa aktarma scripti
├── configs/
│   └── data.yaml                  <- YOLO veri seti tanım dosyası
└── INSTRUCTIONS.md                <- Bu dosya
```

---

## Mevcut Veri Seti Durumu

Aşağıdaki veri setleri işlenmiş ve `robotaksi_yolo/` altına aktarılmıştır.

| Veri Seti | Sınıf | Format | Train | Val | Toplam |
|---|---|---|---|---|---|
| duba_1_teknofest | blue/red/yellow → `0:cone` | YOLOv11 polygon | 913 | 389 | 1302 |
| duba_2_teknofest | traffic_cone → `0:cone` | YOLOv8 bbox | 2788 | 240 | 3028 |
| duba_3_teknofest | Cone → `0:cone` | YOLOv8 bbox | 8458 | 2446 | 10904 |
| engel_araba_1_teknofest | class 1 (car) → `1:araba` | YOLOv11 bbox | 6051 | 2566 | 8617 |
| insan_1_teknofest | Persons → `2:person` | YOLOv8 bbox | 3083 | 893 | 3976 |
| **Toplam** | | | **21294** | **6535** | **27829** |

**Aktif sınıflar:**
- `0: cone` — tüm dubalar (renk fark etmeksizin)
- `1: araba` — araç engeli
- `2: person` — yaya

> engel_araba_1_teknofest kaynağında 11 sınıf mevcuttu (Udacity Self-Driving Car Dataset).
> Sadece **class 1 (car, 30k+ annotation)** tutuldu; trafik lambası, bisikletçi ve yaya sınıfları TEKNOFEST için gerekli olmadığından filtrelendi.
> Class 1 içermeyen 188 görüntü atlandı.

---

## ADIM 1: Ortam Kurulumu

Python 3.9+ ve pip kurulu olduğundan emin olun, ardından:

```bash
pip install ultralytics torch torchvision
```

GPU (NVIDIA) kullanıyorsanız CUDA'lı PyTorch için:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics
```

---

## ADIM 2: Konfigürasyon Kontrolü

`configs/data.yaml` dosyasını açın ve `path` satırını kendi sisteminize göre güncelleyin:

```yaml
# Windows örneği:
path: C:/Users/KULLANICI_ADI/Desktop/TEKNOFEST/görüntü_isleme/engel_tespit/robotaksi_workspace/datasets/robotaksi_yolo

# Linux/Jetson örneği:
path: /home/KULLANICI_ADI/robotaksi_workspace/datasets/robotaksi_yolo
```

---

## ADIM 3: Scriptlerdeki TODO'ları Güncelleme

Tüm `.py` scriptleri içindeki `# TODO: [KULLANICI MÜDAHALESİ]` satırlarını
kendi donanımınıza göre düzenleyin.

| Değişken | Açıklama |
|---|---|
| `MODEL_WEIGHTS` | Başlangıç YOLO modeli (örn. `yolo11m.pt`) |
| `EPOCHS` | Eğitim epoch sayısı (100–300 arası önerilir) |
| `BATCH_SIZE` | GPU VRAM'e göre: 4 / 8 / 16 |
| `DEVICE` | `"cuda"` (GPU) veya `"cpu"` |
| `HALF_PRECISION` | TensorRT FP16 için `True` |

---

## ADIM 4: Çalıştırma Sırası

Tüm komutları `robotaksi_workspace/` klasörü içinden çalıştırın.

### 4.1 Eğitim
```bash
python scripts/train.py
```
Sonuçlar `runs/train/robotaksi_v1/` altına kaydedilir.

### 4.2 Değerlendirme
```bash
python scripts/evaluate.py
```
mAP50, Precision, Recall metrikleri konsola yazdırılır ve JSON olarak kaydedilir.

### 4.3 TensorRT / ONNX Dışa Aktarma
```bash
python scripts/export_model.py
```
NVIDIA GPU gerektirir. Jetson platformları için `EXPORT_FORMAT = "engine"` olarak bırakın.

---

## Yeni Veri Seti Ekleme

Yeni bir veri seti eklemek istediğinizde:

1. Ham veriyi `datasets/raw_data/<veri_seti_adi>/` altına çıkartın.
2. Tüm label'lardaki class ID'nin `0` olduğundan emin olun.
3. Görüntüleri `robotaksi_yolo/images/train/` veya `val/` altına kopyalayın.
4. Label `.txt` dosyalarını `robotaksi_yolo/labels/train/` veya `val/` altına kopyalayın.
5. Bu tabloya yeni satır ekleyin ve `INSTRUCTIONS.md`'yi güncelleyin.

---

## Sık Karşılaşılan Sorunlar

| Sorun | Çözüm |
|---|---|
| `CUDA out of memory` | `BATCH_SIZE` değerini yarıya indirin |
| `No labels found` | `labels/train/` klasöründeki .txt dosyalarının `images/train/` ile eşleştiğini kontrol edin |
| `data.yaml path error` | `path` alanına mutlak yol (absolute path) girin |
| TensorRT kurulum hatası | `pip install tensorrt` veya NVIDIA resmi kurulum kılavuzunu izleyin |

---

## Sınıf ID Referansı

| ID | Sınıf | Açıklama |
|----|-------|----------|
| 0  | cone  | Tüm dubalar (renk fark etmeksizin) |

> Yeni sınıf eklenirse `configs/data.yaml` içindeki `nc` ve `names` alanlarını güncellemeyi unutmayın.
