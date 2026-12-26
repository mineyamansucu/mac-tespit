# Mac vs. Mac Olmayan Bilgisayar Tespiti (Colab)

Bu proje, görsellerdeki bilgisayarları **Mac** (`mac`) ve **Mac Olmayan** (`non_mac`) olarak tespit edip sınıflandıran bir derin öğrenme modelini ve Google Colab eğitim/test akışını içerir.

## Kullanılan Yöntem
- **Sınıflandırma Modeli:** PyTorch + `MobileNetV2` (Transfer Learning)
- **Nesne Tespiti (Kutu Çizimi):** `YOLOv8` (`yolov8n.pt`) ile görseldeki bilgisayar/monitör konumunu tespit edip, kırpılan alanı eğitilmiş Mac/Non-Mac modeline sınıflandırma

## Klasör ve Dosya Yapısı
- `mac_vs_non_mac_colab.ipynb` — Google Colab üzerinde veri indirme, eğitim, doğrulama ve görsel üzerinde kutu çizerek test etme notebook'u
- `mac_classifier_best.pth` — Eğitilmiş en iyi model ağırlıkları

## Veri Seti Yapısı
Eğitim sırasında veri seti aşağıdaki yapıda hazırlanır:
```text
dataset/
├── train/
│   ├── mac/
│   └── non_mac/
└── val/
    ├── mac/
    └── non_mac/
```

## Nasıl Çalıştırılır?
1. `mac_vs_non_mac_colab.ipynb` dosyasını [Google Colab](https://colab.research.google.com/) üzerinde açın.
2. **Çalışma Zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçeneğini aktif edin.
3. Hücreleri sırayla çalıştırarak veri setini indirin, modeli eğitin ve son hücreden fotoğraf yükleyerek sonucu görsel üzerinde test edin.
