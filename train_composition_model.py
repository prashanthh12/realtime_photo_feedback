import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.losses import CategoricalCrossentropy
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
import os

# Your new 2-folder directory
dataset_path = "dataset/composition"
img_size = 224 
batch_size = 32 

# --- 1. DATA PREPARATION ---
datagen = ImageDataGenerator(
    validation_split=0.2,
    horizontal_flip=True,           
    brightness_range=[0.8, 1.2],    
    zoom_range=[0.98, 1.02]         
)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    subset='training',
    class_mode='categorical'
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    subset='validation',
    class_mode='categorical'
)

print(f"\nTraining on {train_data.num_classes} classes: {train_data.class_indices}")

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_data.classes),
    y=train_data.classes
)
class_weight_dict = dict(enumerate(class_weights))

# --- 2. BUILD THE ARCHITECTURE ---
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(img_size, img_size, 3))

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
x = Dense(256, activation='swish')(x) 
x = BatchNormalization()(x)
x = Dropout(0.3)(x)

predictions = Dense(train_data.num_classes, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=predictions)

os.makedirs("models", exist_ok=True)
checkpoint = ModelCheckpoint("models/composition_model.h5", monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)

# ==========================================
# PHASE 1: FAST TRAINING
# ==========================================
print("\n--- PHASE 1: Training top layers (Fast) ---")
base_model.trainable = False 

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), 
    loss=CategoricalCrossentropy(), # Removed label smoothing for sharp 0/1 binary confidence
    metrics=['accuracy']
)

model.fit(train_data, validation_data=val_data, epochs=10, class_weight=class_weight_dict)

# ==========================================
# PHASE 2: HIGH ACCURACY
# ==========================================
print("\n--- PHASE 2: Fine-Tuning top 30 layers (High Accuracy) ---")
base_model.trainable = True
for layer in base_model.layers[:-30]: 
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), 
    loss=CategoricalCrossentropy(), 
    metrics=['accuracy']
)

early_stop = EarlyStopping(monitor='val_accuracy', patience=5, verbose=1, restore_best_weights=True)
lr_scheduler = ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=2, min_lr=1e-7, verbose=1)

model.fit(
    train_data, validation_data=val_data, epochs=25, 
    class_weight=class_weight_dict, callbacks=[checkpoint, early_stop, lr_scheduler]
)

print("\nBest binary model successfully saved as models/composition_model.h5!")