import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

# Model
keras.utils.set_random_seed(42)

model = keras.Sequential([
    keras.Input((2,)),
    layers.Dense(4, activation="sigmoid"),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Load the dataset
train_data = np.loadtxt("train.csv", delimiter=",")
test_data = np.loadtxt("test.csv", delimiter=",")

# Train
X_train = train_data[:, :2]
Y_train = train_data[:, 2:]

model.fit(X_train, Y_train, epochs=100, batch_size=32)


# Test
X_test = test_data[:, :2]
Y_test = test_data[:, 2:]

loss, accuracy = model.evaluate(X_test, Y_test)

print("Loss: " + loss)
print("Test Accuracy: " + accuracy)