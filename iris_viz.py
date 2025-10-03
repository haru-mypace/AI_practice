import tensorflow as tf
import tensorflow.keras as keras
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

# アヤメデータの読み込み
iris_data = pd.read_csv("iris.csv", encoding="utf-8")

# アヤメデータをラベルと入力データに分離する
label = iris_data.loc[:,"Name"]
data  = iris_data.loc[:,["SepalLength","SepalWidth","PetalLength","PetalWidth"]]

# ラベルデータをone-hotベクトルに直す
label_oh = {
    'Iris-setosa': [1, 0, 0], 
    'Iris-versicolor': [0, 1, 0], 
    'Iris-virginica': [0, 0, 1]
}

nums = np.array(list(map(lambda v : label_oh[v] , label)))
data = np.array(data)

# 学習用とテスト用に分割する
data_train, data_test, label_train, label_test = train_test_split(data, nums, train_size=0.8)
# モデル構造を定義
Dense = keras.layers.Dense
model = keras.models.Sequential()
model.add(Dense(10, activation='relu', input_shape=(4,)))
model.add(Dense(3, activation='softmax'))

# モデルを構築
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy'])

# ...アヤメの分類問題を修正（視覚化）...
import matplotlib.pyplot as plt
# Jupyter Notebook内に「plot」を挿入
#matplotlib inline

epochs = 300 # epochsの値を設定
# 学習を実行
result = model.fit(data_train, label_train, batch_size=20, epochs=epochs)

# モデルを評価
score = model.evaluate(data_test, label_test, verbose=1)
print('正解率=', score[1], 'loss=', score[0])

# 学習の様子をグラフに描画
plt.plot(range(1, epochs+1), result.history['accuracy'], label="training")
plt.plot(range(1, epochs+1), result.history['loss'], label="loss")
plt.xlabel('Epochs=' + str(epochs))
plt.ylabel('Accuracy')
plt.legend()
plt.show()
