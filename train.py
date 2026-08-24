# from pathlib import Path
# import numpy as np
# from tensorflow import keras
# from tensorflow.keras.datasets import cifar10
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout, BatchNormalization
# from sklearn.metrics import accuracy_score
# import joblib

# MODEL_PATH = Path("model_cifar.h5")
# CLASS_NAMES_PATH = Path("class_names_cifar.joblib")

# def train_model() -> None:
#     (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    
#     x_train = x_train.astype("float32") / 255.0
#     x_test = x_test.astype("float32") / 255.0
#     y_train = keras.utils.to_categorical(y_train, 10)
#     y_test = keras.utils.to_categorical(y_test, 10)

#     class_names = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
#     joblib.dump(class_names, CLASS_NAMES_PATH)

#     model = Sequential([
#         Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3), padding='same'),
#         BatchNormalization(),
#         MaxPooling2D((2, 2)),
#         Dropout(0.25),

#         Conv2D(64, (3, 3), activation='relu', padding='same'),
#         BatchNormalization(),
#         MaxPooling2D((2, 2)),
#         Dropout(0.25),

#         Conv2D(128, (3, 3), activation='relu', padding='same'),
#         BatchNormalization(),
#         MaxPooling2D((2, 2)),
#         Dropout(0.25),

#         Flatten(),
#         Dense(512, activation='relu'),
#         BatchNormalization(),
#         Dropout(0.5),
#         Dense(10, activation='softmax')
#     ])

#     model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

#     model.fit(x_train, y_train, epochs=10, batch_size=64, validation_split=0.2, verbose=1)

#     model.save(MODEL_PATH) # Save for API

#     y_pred = model.predict(x_test)
#     accuracy = accuracy_score(np.argmax(y_test, axis=1), np.argmax(y_pred, axis=1))
#     print(f"Test Accuracy: {accuracy:.4f}")

# if __name__ == "__main__":
   # train_model()
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout, BatchNormalization

MODEL_PATH = "model_cifar.h5" 

def train_model() -> None:
    print("Loading CIFAR-10...")
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    
    # Normalize
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    
    # One-hot labels
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)

    # 1. Data Augmentation
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ])

    # 2. Model Architecture
    model = Sequential([
        layers.Input(shape=(32, 32, 3)),
        data_augmentation,

        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.2),

        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),

        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.4),

        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ])

    optimizer = keras.optimizers.Adam(learning_rate=0.001)

    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # 3. Callbacks: Save Best + Stop Early
    checkpoint = keras.callbacks.ModelCheckpoint(
        MODEL_PATH, 
        save_best_only=True, 
        monitor='val_accuracy',
        mode='max',
        verbose=1
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_accuracy', 
        patience=5,              
        restore_best_weights=True,
        verbose=1
    )

    print("Starting Training...")
    # 4. Train
    history = model.fit(
        x_train, y_train, 
        epochs=25, 
        batch_size=64, 
        validation_split=0.2, 
        callbacks=[checkpoint, early_stop],
        verbose=1
    )

    # 5. Final Evaluation on Test set
    print("\nLoading best model and evaluating on test set...")
    best_model = keras.models.load_model(MODEL_PATH)
    test_loss, test_acc = best_model.evaluate(x_test, y_test, verbose=0)
    print(f"\n================================")
    print(f"Best Model Test Accuracy: {test_acc:.4f}")
    print(f"================================")

if __name__ == "__main__":
    train_model()