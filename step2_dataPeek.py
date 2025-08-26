from tensorflow import keras 
import matplotlib.pyplot as plt
import numpy as np

#Load data
(x_train, y_train), (x_test, y_test)=keras.datasets.mnist.load_data()

print("Train", x_train.shape, y_train.shape)
print("Test", x_test.shape, y_test.shape)
print("Pxiel range", x_train.min(),"to", x_train.max())


x_train=x_train.astype("float32")
y_train=y_train.astype("float32")
print("After normalization")
print("Pixel range", x_train.min(),x_train.max())

x_train=x_train.reshape(-1, 28*28)
x_test=x_test.reshape(-1, 28*28)
print("New shape (train):", x_train.shape)
print("New shape (test):", x_test.shape)

fig, axes = plt.subplots(1, 5, figsize=(10,2))
for i, ax in enumerate(axes):
    ax.imshow(x_train[i], cmap='gray')
    ax.set_title(f"label: {y_train[i]}")
    ax.axis('off')



plt.tight_layout()
plt.show()