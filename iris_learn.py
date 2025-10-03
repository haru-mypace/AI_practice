from sklearn import datasets
from sklearn.model_selection import train_test_split
import keras
from keras.models import Sequential
from keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

from tensorflow.keras import utils
import matplotlib.pyplot as plt
# Jupyter Notebook内に「plot」を挿入
# %matplotlib inline

# アヤメデータを読み込む
iris = datasets.load_iris()

in_size = 4
nb_classes = 3

# ラベルデータをone-hotベクトルに直す
data = iris.data
label = to_categorical(iris.target, nb_classes)

# 学習用とテスト用に分離
data_train, data_test, label_train, label_test = train_test_split(data, label, test_size = 0.2, train_size = 0.8, shuffle = True)

# モデルを定義
model = Sequential()
model.add(Dense(512, activation='relu', input_shape=(in_size,)))
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(nb_classes, activation='softmax'))

# コンパイル
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy'])

epochs=50
# 学習を実行
result = model.fit(data_train, label_train, batch_size=20, epochs=epochs)

# モデルを保存
model.save('iris_model.keras')

# モデルを評価
score = model.evaluate(data_test, label_test, verbose=1)
print('正解率=', score[1], 'loss=', score[0])

# 学習の様子をグラフに描画
plt.plot(range(1, epochs+1),
    result.history['accuracy'], label="training")
plt.plot(range(1, epochs+1),
    result.history['loss'], label="loss")
plt.xlabel('Epochs=' + str(epochs))
plt.ylabel('Accuracy')
plt.legend()
plt.show()
