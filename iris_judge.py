from sklearn import datasets
import random
import numpy as np
import keras
from keras.models import load_model
from tensorflow.keras.utils import to_categorical

# アヤメデータを読み込む
iris = datasets.load_iris()

in_size = 4
nb_classes=3

# ラベルデータをone-hotベクトルに直す
data  = iris.data
label = to_categorical(iris.target, nb_classes)

# 全データの中からテストデータを選択
i = random.randint(0, len(data)-1)

# モデルを読み込む
model = load_model('iris_model.keras')

# テストデータを生成
pre_data = np.array([data[i]])
# テストデータを評価
pre = model.predict(pre_data)

# 判定結果の表示
print("テストデータ：", data[i])
print("判定結果：{0}　｜　正解品種：{1}".format(pre.argmax(), label[i].argmax()))
print("※備考")
print("判定結果のラベル（品種）ごとの確率=", pre) 
