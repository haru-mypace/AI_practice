import keras
from keras.models import load_model
import cv2
import numpy as np
# ラベル情報
labels = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
im_size = 32 * 32 * 3

import matplotlib.pyplot as plt
# Jupyter Notebook内に「plt」を挿入
# %matplotlib inline

# モデルを読み込む
model = load_model('cifar10-mlp_model.h5')
# 学習済み重みデータを読み込む
model.load_weights('cifar10-mlp.weights.h5')

# OpenCVを使って未知画像を読み込む
im = cv2.imread('test-car.jpg')

# 色空間を変換して，リサイズ
im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
im = cv2.resize(im, (32, 32))

plt.imshow(im) # 未知画像を出力
plt.show()

# MLPで学習した画像データに合わせる
im = im.reshape(im_size).astype('float32') / 255

# 予測する
r = model.predict(np.array([im]), batch_size=32,verbose=1)
res = r[0]

# 結果を表示する
for i, acc in enumerate(res):
    print("score of {label:10}： {score:3}".format(label=labels[i], score=int(acc * 100)))
print("---")
print("判定した結果：", labels[res.argmax()])
