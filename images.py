import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

# 1. Download CIFAR-10 test set
(_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
y_test = y_test.flatten()

CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

print("Saving 1 image for each class...")

# 2. Find first image of each class and save it
for class_id, class_name in enumerate(CLASS_NAMES):
    # get index of first image with this class
    idx = np.where(y_test == class_id)[0][0]
    img = x_test[idx]
    
    # Save as PNG
    plt.imsave(f'test_{class_name}.png', img)
    print(f"Saved: test_{class_name}.png")

print("\nDone! Check your CIFAR-10 folder. Now upload these to the web app.")