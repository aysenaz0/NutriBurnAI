# NutriBurnAI — Yapay Zekâ Destekli Yemek Tanıma ve Kalori Takip Projesi

**NutriBurnAI**, kamera veya galeriden alınan yemek fotoğraflarını derin öğrenme modeliyle sınıflandırarak kalori/makro besin takibi, su takibi ve egzersiz önerisi sunmak amacıyla geliştirilen uçtan uca bir staj projesidir.

> **Not:** Bu depo, projenin **yapay zekâ model eğitimi, TFLite dönüşümü ve test** kodlarını (Python) ile staj çalışma notlarını içerir. Veri seti (`CombinedFood/`, `dataset/`), eğitilmiş model dosyaları (`*.keras`, `*.tflite`) ve geliştirilen **Flutter + Firebase mobil uygulamasının (`NutriBurnApp`)** kaynak kodları bu depoda yer almamaktadır; ancak mobil uygulamanın mimarisi ve özellikleri aşağıda özetlenmiştir.

---

## Proje Kapsamı ve Mimarisi

Proje iki ana bölümden oluşmaktadır:

1. **Yapay Zekâ / Görüntü Sınıflandırma (Bu Depodaki Python Kodları)**
   - **Veri Seti:** Kaggle **CombinedFood** veri seti (Türk mutfağından yemekleri de içeren **107 yemek sınıfı**).
   - **Veri Bölme (`dataset_hazirla.py`):** Görseller sınıf bazında %80 eğitim (`dataset/train`) ve %20 doğrulama (`dataset/validation`) olarak ayrılmıştır.
   - **Model Mimarisi (`main.py`):** Transfer learning yaklaşımıyla **EfficientNetB0** (`include_top=False`, `weights="imagenet"`, giriş boyutu `224×224×3`) taban modeli üzerine:
     - `GlobalAveragePooling2D`
     - `BatchNormalization`
     - `Dropout(0.5)`
     - `Dense(256, activation="relu")`
     - `Dropout(0.4)`
     - `Dense(107, activation="softmax")`
   - **Veri Artırma & Dengeleme:** `RandomFlip`, `RandomRotation(0.15)`, `RandomZoom(0.2)`, `RandomContrast(0.2)` ve sınıf dengesizliği için `sklearn.utils.class_weight.compute_class_weight("balanced")`.
   - **Eğitim Ayarları:** `Adam` optimizer, `sparse_categorical_crossentropy` kayıp fonksiyonu, `EarlyStopping`, `ModelCheckpoint` (`best_model.keras`) ve `ReduceLROnPlateau` callback'leri.
   - **Mobil Dönüşüm (`cevir.py`):** Eğitilen `food_model_final.keras` modeli, doğruluk kaybını önlemek amacıyla float32 (quantization kapalı) olarak `food_model.tflite` formatına dönüştürülmüştür.
   - **Tahmin Testi (`predict.py`):** Tekil yemek görseli üzerinde tahmin ve güven skoru kontrolü (`< %50` için bilinmeyen uyarısı) ile örnek kalori sözlüğü çıktısı.

2. **Mobil Uygulama — `NutriBurnApp` (Flutter + Firebase + TFLite)**
   *(40 günlük yaz stajı raporlarından özetlenmiştir; mobil kaynak kodlar bu depoda bulunmamaktadır.)*
   - **Kimlik Doğrulama:** `Firebase Authentication` (e-posta/şifre ile giriş, kayıt, yeniden doğrulamalı şifre değiştirme).
   - **Kişiselleştirilmiş Kalori Hedefi:** **Mifflin-St Jeor** formülüyle BMR ve aktivite katsayısı üzerinden TDEE hesabı (`CalorieCalculator`).
   - **Firestore Veritabanı Şeması:**
     - `users/{uid}` — Kullanıcı profili ve günlük kalori hedefi
     - `users/{uid}/days/{tarih}` — Günlük özet (kalori, su, yakılan kalori)
     - `users/{uid}/days/{tarih}/foods` — Günlük yemek kayıtları
     - `users/{uid}/days/{tarih}/exercises` — Günlük egzersiz kayıtları
     - `foods_db` — Kalori, protein, karbonhidrat, yağ, `displayName` ve `servingInfo` bilgileri
   - **Kamera ile Yemek Tanıma:** `image_picker` ve `tflite_flutter` ile cihaz üzerinde çıkarım; düşük güven skorunda (`< %70`) turuncu uyarı ve manuel düzeltme yönlendirmesi.
   - **Manuel Yemek Arama:** `foods_db` üzerinden arama yaparak yemek ekleme.
   - **Su Takibi:** Günlük su tüketimini +250 ml / +500 ml adımlarla artırma.
   - **Egzersiz Önerisi ve Takibi:** MET tabanlı kalori yakım formülü (`kcal/dk = MET × 3.5 × kilo / 200`) ile öğün sonrası egzersiz süresi önerileri ve bağımsız egzersiz geçmişi.
   - **Profil ve Geçmiş:** Boy/kilo/yaş/aktivite güncelleme (hedef kaloriyi otomatik yeniden hesaplama), şifre güncelleme ve son 7 günün özetini gösteren **Geçmişim** ekranı.

---

## Model Eğitim İlerlemesi

Staj raporlarındaki deney sonuçlarına göre doğrulama doğruluğu (`val_accuracy`) aşama aşama şu şekilde yükselmiştir:

| Aşama | Yaklaşım | Doğrulama Doğruluğu |
|---|---|---:|
| Başlangıç denemesi | İlk eğitim | ~%45 |
| 1. Aşama | EfficientNetB0 dondurulmuş (sadece sınıflandırma başlığı) | **%61,31** |
| Fine-Tuning 1 | Son katmanların bir kısmı eğitime açıldı | **%71,43** |
| Fine-Tuning 2 | Son 50 katman açık, düşük öğrenme oranı (`5e-5`), 6 epoch | **%76,05** |
| Fine-Tuning 3 | Son 50 katman açık, düşük öğrenme oranı (`5e-5`), 8 epoch | **%77,83** |

### Geliştirme Sırasında Çözülen Önemli Teknik Sorunlar
- **Web Hedefinde `tflite_flutter` Uyumsuzluğu:** Paket `dart:ffi` kullandığı için web derlemesinde hata verdi; testler Android emülatör/gerçek cihaz üzerinde yürütüldü.
- **Çifte Normalizasyon Hatası:** `efficientnet.preprocess_input` pass-through çalıştığı (normalizasyon EfficientNet katmanının içinde olduğu) için Flutter tarafında ayrıca `[-1, 1]` normalizasyonu yapılması tüm fotoğraflarda aynı sınıfın tahmin edilmesine yol açtı. Flutter girişine ham `0–255` piksel değerleri verilerek çözüldü.
- **Koleksiyon ve Alan Adı Eşleşmesi:** Firestore `foods_db` koleksiyon adı ve farklı besin alanı isimlendirmeleri esnek normalizasyon fonksiyonu (`_normalizeFoodData`) ile giderildi.

---

## Depo İçeriği

| Dosya | Açıklama |
|---|---|
| `dataset_hazirla.py` | `CombinedFood/images` klasörünü %80 eğitim / %20 doğrulama olarak böler |
| `main.py` | EfficientNetB0 transfer learning + fine-tuning eğitim kodu |
| `cevir.py` | `food_model_final.keras` modelini `food_model.tflite` formatına dönüştürür |
| `predict.py` | Kayıtlı `.keras` modeliyle tekil görüntü üzerinde tahmin testi yapar |
| `veri_analizi.py` / `veri_analizi2.py` | Veri seti inceleme scriptleri |
| `labels.txt` | Modelin tanıdığı 107 yemek sınıfının alfabetik listesi |
| `test*.jpg` | Örnek test görselleri |
| `# NutriBurn Projesi — 40 Günlük Sta.txt` | 40 günlük staj geliştirme planı ve teknik özet notları |
| `ilkAIbaglantısı.txt` | İlk model/AI bağlantı notları |

---

## Kullanılan Teknolojiler

- **Yapay Zekâ & Veri:** Python, TensorFlow / Keras, EfficientNetB0, TensorFlow Lite, scikit-learn, NumPy, Matplotlib
- **Mobil & Backend (Staj Uygulaması):** Flutter, Dart, Firebase Authentication, Cloud Firestore, `tflite_flutter`, `image_picker`, `fl_chart`, `provider`, `intl`

---

## Kurulum ve Çalıştırma (Python Model Kısmı)

1. Gerekli Python paketlerini yükleyin:
   ```bash
   pip install tensorflow matplotlib numpy scikit-learn pillow
   ```
2. Kaggle **CombinedFood** veri setini indirip `CombinedFood/images/` klasörüne çıkarın.
3. Eğitim ve doğrulama klasörlerini oluşturun:
   ```bash
   python dataset_hazirla.py
   ```
4. Modeli eğitin:
   > Not: `main.py` dosyasında sınıf adlarını kontrol etmek için eklenmiş bir `exit()` satırı bulunur; tam eğitimi başlatmadan önce o satırı kaldırın veya yorum satırı yapın.
   ```bash
   python main.py
   ```
5. Modeli mobil uyumlu `.tflite` formatına dönüştürün:
   ```bash
   python cevir.py
   ```
6. Tekil görsel üzerinde test edin:
   ```bash
   python predict.py
   ```

---

## İleride Geliştirilebilecek Özellikler

- Gün sonu yapay zekâ destekli beslenme yorumu
- Rozet / başarı sistemi ve haftalık grafik ekranı
- Kullanıcı tarafından özelleştirilebilir günlük su hedefi
- Firestore güvenlik kurallarının sıkılaştırılması
- Model doğruluğunu artırmak için ek veri temizliği ve sınıf bazlı değerlendirme (confusion matrix / F1 skoru)

---

*Bu proje 40 günlük yazılım geliştirme stajı kapsamında (Araf Yazılım ve Otomasyon) geliştirilmiştir.*
