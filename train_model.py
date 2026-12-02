import os
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# =========================
# 1. SETTINGS
# =========================

DATASET_PATH = "dataset/eye"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 8
SEED = 123


# =========================
# 2. LOAD DATASET
# =========================

train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["jaundice", "normal"]
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["jaundice", "normal"]
)


# =========================
# 3. IMPROVE PERFORMANCE
# =========================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)
validation_dataset = validation_dataset.prefetch(AUTOTUNE)


# =========================
# 4. DATA AUGMENTATION
# =========================

data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
])


# =========================
# 5. PRE-TRAINED MODEL
# =========================

base_model = MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False


# =========================
# 6. BUILD OUR MODEL
# =========================

inputs = keras.Input(shape=(160, 160, 3))

x = data_augmentation(inputs)

x = preprocess_input(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(1, activation="sigmoid")(x)

model = keras.Model(inputs, outputs)


# =========================
# 7. COMPILE
# =========================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# =========================
# 8. SHOW MODEL
# =========================

#model.summary()


# =========================
# 9. TRAIN
# =========================

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,

   epochs=EPOCHS
)
# =========================
# 9A. EVALUATE MODEL
# =========================

loss, accuracy = model.evaluate(validation_dataset, verbose=1)

print("\n===================================")
print("MODEL EVALUATION")
print("Validation Loss:", loss)
print("Validation Accuracy:", accuracy * 100, "%")
print("===================================")

# =========================
# 10. SAVE MODEL
# =========================

os.makedirs("model", exist_ok=True)

model.save("model/jaundice_eye_model.keras")

print("\n===================================")
print("MODEL TRAINING COMPLETED!")
print("Model saved at:")
print("model/jaundice_eye_model.keras")
print("===================================")
