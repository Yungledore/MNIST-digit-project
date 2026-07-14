import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Flatten(),
    layers.Dense(128, activation=tf.keras.layers.LeakyReLU(negative_slope=0.1)),
    layers.Dense(64, activation=tf.keras.layers.LeakyReLU(negative_slope=0.1)),
    layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer="rmsprop",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(x_train, y_train, batch_size=32, epochs=10)

test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc}")

predictions = model.predict(x_test)
plt.imshow(x_test[0].squeeze(), cmap=plt.cm.binary)
plt.title(f"Predicted: {predictions[0].argmax()}")
plt.axis("off")
plt.show()