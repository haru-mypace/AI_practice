from keras.datasets import cifar10
from PIL import Image
import matplotlib.pyplot as plt
# Jupyter Notebook内に「plt」を挿入
# %matplotlib inline

# CIFAR-10のデータを読み込む
(data_train, label_train), (data_test, label_test) = cifar10.load_data()

# 40個のサンプルを表示
plt.figure(figsize=(10, 10))
labels = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
for i in range(0, 40):
    im = Image.fromarray(data_train[i])
    plt.subplot(5, 8, i + 1)
    plt.title(labels[label_train[i][0]])
    plt.tick_params(labelbottom="off", bottom="off") # x軸をオフ
    plt.tick_params(labelleft="off", left="off")     # y軸をオフ
    plt.imshow(im)

plt.show()
