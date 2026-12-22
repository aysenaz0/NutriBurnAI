import os
import random
from PIL import Image
import matplotlib.pyplot as plt

# ==============================
# DOSYA YOLLARI
# ==============================

train_path = "food-101/train"
validation_path = "food-101/validation"

# ==============================
# SINIFLARI OKU
# ==============================

train_classes = sorted(os.listdir(train_path))
validation_classes = sorted(os.listdir(validation_path))

print("="*60)
print("FOOD-101 VERİ SETİ ANALİZİ")
print("="*60)

print(f"\nTrain klasöründeki sınıf sayısı      : {len(train_classes)}")
print(f"Validation klasöründeki sınıf sayısı : {len(validation_classes)}")

# ==============================
# TOPLAM RESİM SAYISI
# ==============================

train_image_count = 0

for cls in train_classes:
    train_image_count += len(os.listdir(os.path.join(train_path, cls)))

validation_image_count = 0

for cls in validation_classes:
    validation_image_count += len(os.listdir(os.path.join(validation_path, cls)))

print(f"\nTrain görüntü sayısı      : {train_image_count}")
print(f"Validation görüntü sayısı : {validation_image_count}")
print(f"Toplam görüntü sayısı     : {train_image_count + validation_image_count}")

# ==============================
# İLK 10 SINIF
# ==============================

print("\nİlk 10 yemek sınıfı\n")

for i, cls in enumerate(train_classes[:10], start=1):
    print(f"{i}. {cls}")

# ==============================
# HER SINIFTA KAÇ RESİM VAR
# ==============================

class_counts = []

for cls in train_classes:

    count = len(os.listdir(os.path.join(train_path, cls)))

    class_counts.append(count)

print("\nHer sınıftaki minimum resim :", min(class_counts))
print("Her sınıftaki maksimum resim :", max(class_counts))
print("Ortalama resim sayısı        :", sum(class_counts)/len(class_counts))

# ==============================
# SINIF DAĞILIMI GRAFİĞİ
# ==============================

plt.figure(figsize=(15,5))

plt.bar(train_classes, class_counts)

plt.xticks(rotation=90)

plt.xlabel("Yemek Sınıfları")

plt.ylabel("Resim Sayısı")

plt.title("Train Veri Setindeki Sınıf Dağılımı")

plt.tight_layout()

plt.show()

# ==============================
# RASTGELE 6 GÖRSEL GÖSTER
# ==============================

plt.figure(figsize=(12,8))

for i in range(6):

    random_class = random.choice(train_classes)

    image_name = random.choice(
        os.listdir(os.path.join(train_path, random_class))
    )

    image_path = os.path.join(train_path, random_class, image_name)

    image = Image.open(image_path)

    plt.subplot(2,3,i+1)

    plt.imshow(image)

    plt.title(random_class)

    plt.axis("off")

plt.tight_layout()

plt.show()

print("\nVeri analizi başarıyla tamamlandı.")