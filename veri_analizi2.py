import random
import matplotlib.pyplot as plt
from PIL import Image
import os

train_path = "food-101/train"

classes = sorted(os.listdir(train_path))

plt.figure(figsize=(12,8))

for i in range(6):

    cls = random.choice(classes)

    img_name = random.choice(
        os.listdir(os.path.join(train_path, cls))
    )

    img_path = os.path.join(train_path, cls, img_name)

    img = Image.open(img_path)

    plt.subplot(2,3,i+1)

    plt.imshow(img)

    plt.title(cls)

    plt.axis("off")

plt.tight_layout()

plt.show()