import keras
from keras.datasets import cifar10
from keras.models import Sequential
from keras.layers import Dense, Dropout
import matplotlib.pyplot as plt
# Jupyter Notebook内に「plt」を挿入
# %matplotlib inline

num_classes = 10
im_rows = 32
im_cols = 32
im_size = im_rows * im_cols * 3

# データを読み込む
(data_train, label_train), (data_test, label_test) = cifar10.load_data()

# データを一次元配列に変換
data_train = data_train.reshape(-1, im_size).astype('float32') / 255
data_test  = data_test.reshape(-1, im_size).astype('float32') / 255

# ラベルデータをOne-Hot形式に変換
label_train = keras.utils.to_categorical(label_train, num_classes)
label_test  = keras.utils.to_categorical(label_test, num_classes)

# モデルを定義
model = Sequential()
model.add(Dense(512, activation='relu', input_shape=(im_size,)))
model.add(Dense(num_classes, activation='softmax'))

# コンパイル
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy'])

# 学習を実行
hist = model.fit(data_train, label_train,
    batch_size=32, epochs=50,
    verbose=1,
    validation_data=(data_test, label_test))

# モデルを保存
model.save('cifar10-mlp_model.h5')
# 学習済み重みデータを保存
model.save_weights('cifar10-mlp.weights.h5')

# モデルを評価
score = model.evaluate(data_test, label_test, verbose=1)
print('正解率=', score[1], 'loss=', score[0])

# 学習の様子をグラフへ描画
plt.plot(hist.history['accuracy'])
plt.plot(hist.history['val_accuracy'])
plt.title('Accuracy')
plt.legend(['train', 'test'], loc='upper left')
plt.show()
plt.plot(hist.history['loss'])
plt.plot(hist.history['val_loss'])
plt.title('Loss')
plt.legend(['train', 'test'], loc='upper left')
plt.show()
