from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint
import tensorflow as tf

# ======================
# Build Model
# ======================

model = Sequential([
    Conv2D(100, (3,3), activation='relu', input_shape=(150,150,3)),
    MaxPooling2D(2,2),

    Conv2D(100, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dropout(0.5),
    Dense(50, activation='relu'),
    Dense(2, activation='softmax')   # 2 classes
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',   #FIXED
    metrics=['accuracy']
)

# ======================
# Data Generators
# ======================

TRAINING_DIR = "C:/Users/mansu/Desktop/general folder for python/DeepLearning/face-mask-detector-project/Dataset/train"
VALIDATION_DIR = "C:/Users/mansu/Desktop/general folder for python/DeepLearning/face-mask-detector-project/Dataset/test"

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

validation_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAINING_DIR,
    batch_size=10,
    target_size=(150,150),
    class_mode='categorical'   # ✅ Important
)

validation_generator = validation_datagen.flow_from_directory(
    VALIDATION_DIR,
    batch_size=10,
    target_size=(150,150),
    class_mode='categorical'
)

# ======================
# Save Best Model
# ======================

checkpoint = ModelCheckpoint(
    "best_model.h5",     # ✅ simple filename
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# ======================
# Train
# ======================

history = model.fit(
    train_generator,
    epochs=10,
    validation_data=validation_generator,
    callbacks=[checkpoint]
)

print("Training Complete!")
