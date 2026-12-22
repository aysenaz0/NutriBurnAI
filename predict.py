import tensorflow as tf
import os
import numpy as np
from tensorflow.keras.preprocessing import image

# modeli yükle
model = tf.keras.models.load_model("food_model_final.keras")

# class isimleri (EĞİTİMDEKİYLE AYNI SIRADA OLMALI)
class_names = sorted(os.listdir("dataset/train"))

# 🔥 kalori sözlüğü
kalori_dict = {
    "pizza": 280,
    "baklava": 350,
    "adana_kebap": 400,
    "hamburger": 295,
    "pasta": 350,
    "salata": 150,
    "pilav": 320,
    "corba": 120,
}


def tahmin_et(img_path):
    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions)
    confidence = np.max(predictions)
    yemek = class_names[predicted_class]

    print(f"Tahmin: {yemek} ({confidence*100:.2f}%)")

    # 🔥 UNKNOWN KONTROL
    if confidence < 0.5:
        print("⚠️ Bu yemek veri setinde yok olabilir")
        return

    # 🔥 KALORİ
    kalori = kalori_dict.get(yemek, "Bilinmiyor")

    print(f"🔥 Kalori: {kalori} kcal")


# TEST
tahmin_et("test13.jpg")