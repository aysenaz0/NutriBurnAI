import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

def veri_yukle():
    train_dataset = tf.keras.utils.image_dataset_from_directory(           #eğitim ve doğrulama klasörlerindeki resimleri otomatik okuyup TensorFlow veri kümesine dönüştürüyor.
        "dataset/train",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        "dataset/validation",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    class_names = train_dataset.class_names

    # 💣 DAHA GÜÇLÜ AUGMENTATION, veri artırma
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomContrast(0.2),
    ])
    train_dataset = train_dataset.map(                               #map() fonksiyonu bir veri kümesindeki (Dataset) her elemana aynı işlemi uygular. tek tek uygulamak ımkansızdır
        lambda x, y: (data_augmentation(x, training=True), y),             #return data_augmentation(x, training=True), y lamda bu kod bloguyla aynı ıslemı yapar 
        num_parallel_calls=AUTOTUNE                                                       #def islem(x, y): x (tek tek tum hepsı batch sıze ddekı) resimleri temsıl eder, y etıketlerı temsıl eder (pizza 1 hamburger 2 vs gıbı)
 )

    # NORMALİZASYON
    train_dataset = train_dataset.map(
        lambda x, y: (tf.keras.applications.efficientnet.preprocess_input(x), y),#preprocess_input() EfficientNet'in beklediği giriş formatını hazırlar.
        num_parallel_calls=AUTOTUNE                                              #Piksel değerleri modele uygun biçime dönüştürülür.
    )
    validation_dataset = validation_dataset.map(
        lambda x, y: (tf.keras.applications.efficientnet.preprocess_input(x), y),
        num_parallel_calls=AUTOTUNE
    )

    # CLASS WEIGHT
    labels = []#bos bir liste olusturuyoruz
    for _, y in train_dataset:#x i kullanmayacagım y yı kullanacagım demek,
        labels.extend(y.numpy())#etiketler listeye eklenıyor

    labels = np.array(labels)

    class_weights = compute_class_weight(
        class_weight="balanced",                               #Her sınıfı dengeli kabul edecek şekilde ağırlıkları otomatik hesapla."
        classes=np.unique(labels),                                   #tum sınıflar bulunur
        y=labels                                                      #hesaplama yapılacak bütün etiketler gönderilir.
    )

    class_weights_dict = dict(enumerate(class_weights))

    return (
        train_dataset.prefetch(AUTOTUNE),#prefetch ile Model doğrulama yaparken yeni batch'ler önceden hazırlanır.
        validation_dataset.prefetch(AUTOTUNE),
        class_names,
        class_weights_dict
    )

# -----------------------
# MODEL
# -----------------------
def model_olustur(num_classes):
    base_model = tf.keras.applications.EfficientNetB0(                                           #google tarafından geliştirilmiş, hazır egıtılmıs,cok guclu bır gorutu sınıflandırma mdelıdır 
        include_top=False,                                                                              #Son sınıflandırma katmanını alma.cunku zaten kategorısı yemekdır#cnn modelıdır.cnn:resimleri tanımak için geliştirilmiş özel bir sinir ağıdır.
        weights="imagenet",                                                                                    #weights="imagenet" ne yapıyor?                 
        input_shape=(224, 224, 3)                                                             #TensorFlaw e soyler:Modeli sıfırdan başlatma. ImageNet üzerinde öğrenilmiş ağırlıkları yükl #Transfer Learning şu demektir:Daha önce büyük bir veri setinde eğitilmiş modeli alıp kendi problemimize uyarlamak.
    )
    base_model.trainable = False                                                              #Bu modelin ağırlıkları eğitim sırasında değişmesin
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)                                          #x artık EfficientNet'in çıkardığı ozellıklerdır

    x = tf.keras.layers.GlobalAveragePooling2D()(x)                                    #Her özellik haritasının ortalamasını alır.
    x = tf.keras.layers.BatchNormalization()(x)                                                           #dengelemek ıcın
    x = tf.keras.layers.Dropout(0.5)(x)                                                       #ezberlemeyi (Overfitting) azaltmak için kullanılır.her eğitim adımında farklı nöronlar aktif olur.

    x = tf.keras.layers.Dense(256, activation="relu")(x)                                              #Dense nedir:her nöronun bir sonraki katmandaki bütün nöronlara bağlı olduğu tam bağlantılı (Fully Connected) katmandır.
    x = tf.keras.layers.Dropout(0.4)(x)

    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)                                #Softmax, modelin çıktısını olasılık değerlerine dönüştürür.
    model = tf.keras.Model(inputs, outputs)                                                                       #Bu satır artık bütün katmanları birleştirerek tek bir model oluşturur.

    return model, base_model

# -----------------------
# FINE TUNE
# -----------------------
def fine_tune(base_model):
    base_model.trainable = True
    for layer in base_model.layers[:-50]:          #son 50 katmanı ac daha ozel bilgiler ogrensın
        layer.trainable = False

# -----------------------
# BAŞLA
# -----------------------
train_dataset, validation_dataset, class_names, class_weights = veri_yukle()
print(class_names)
exit()  # 🔥 BUNU EKLE
model, base_model = model_olustur(len(class_names))
# 💣 CALLBACKS UPGRADE
callbacks = [                                                                                         #geri çağırma mekanizması.callback'ler modeli kontrol eden yardımcı araçlardır
    tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),                              #model 4 epoch da ıyılesmezse egıtımı durdur.                                
    tf.keras.callbacks.ModelCheckpoint(                                                                 #modelı kayıt eder
        "best_model.keras",
        monitor="val_accuracy",
        save_best_only=True
    ),                                                                                                # 💣 LR düşür (ÇOK ETKİLİ)callback öğrenme hızını otomatik düşürür.Learning Rate) çok yüksek olursa optımum noktayı kacırabılır
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=1e-6
    )
]

# -----------------------
# 1. AŞAMA
# -----------------------
model.compile(                                                                                  #modeli eğitime hazır hale getirir.
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),                                       #modelin ağırlıklarını güncelleyen algoritmadır.
    loss="sparse_categorical_crossentropy",                                                        #modelin yaptığı hatayı hesaplar.
    metrics=["accuracy"]
)

print("\n1. aşama...\n")

history1 = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10,                                # 💣 artırdık
    class_weight=class_weights,
    callbacks=callbacks
)

# -----------------------
# FINE-TUNING
# -----------------------
print("\nFine-tuning...\n")

fine_tune(base_model)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),  # 💣 daha düşük
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10,
    class_weight=class_weights,
    callbacks=callbacks
)

model.save("food_model_final.keras")

# -----------------------
# GRAFİK
# -----------------------
acc = history1.history["accuracy"] + history2.history["accuracy"]
val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
plt.plot(acc, label="Train")
plt.plot(val_acc, label="Validation")
plt.legend()
plt.title("Accuracy")
plt.show()

print("\nSON VAL ACC:", val_acc[-1])