## Adım 1: Veri Setlerini İndirme
Lütfen aşağıdaki veri setlerini manuel olarak indirin ve zip dosyalarını `datasets/raw_data/` klasörüne çıkartın.
- **FSOCO Duba Verisi:** (Formula Student Objects in Context üzerinden sarı, mavi, turuncu dubalar)
- **Roboflow Bariyer Verisi:** (Roboflow Universe üzerinden 'Teknofest Robotaksi Bariyer' araması yaparak)
- **Yaya Verisi:** (Eflatun veya filtrelenmiş CrowdHuman üzerinden)

*Not: Verileri YOLO formatında indirdiğinizden emin olun.*

## Adım 2: Verileri Taşıma
İndirdiğiniz görselleri `datasets/robotaksi_yolo/images/train` (ve `val`), etiket txt dosyalarını ise `datasets/robotaksi_yolo/labels/train` (ve `val`) içine taşıyın.

## Adım 3: Çalıştırma Sırası
1. `configs/data.yaml` dosyasındaki yolları kontrol edin.
2. Scriptlerdeki `TODO` alanlarını kendi sisteminize göre güncelleyin.
3. `python scripts/train.py` ile eğitimi başlatın.