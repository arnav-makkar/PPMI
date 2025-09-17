import os
import pydicom  # For reading DICOM files
import cv2      # For resizing images
import numpy as np
from sklearn.model_selection import train_test_split
from glob import glob

# Define constants
IMG_SIZE = 224
# The paper isn't explicit, but related PPMI studies often use a specific slice.
# We'll take the 41st slice (index 40) as suggested by similar research.
# If your DICOMs are single images, not volumes, you'd just use .pixel_array
SLICE_INDEX = 40 

def load_data(base_dir):
    """
    Loads all DICOM files from the PD and control PPMI folders,
    extracts a slice, and prepares it for the model.
    """
    pd_files = glob(os.path.join(base_dir, 'PD', 'PPMI', '*.dcm'))
    control_files = glob(os.path.join(base_dir, 'control', 'PPMI', '*.dcm'))
    
    all_files = [(f, 1) for f in pd_files] + [(f, 0) for f in control_files]
    
    images = []
    labels = []
    
    print(f"Found {len(pd_files)} PD files and {len(control_files)} control files.")
    
    for file_path, label in all_files:
        try:
            # Read the DICOM file
            dicom_data = pydicom.dcmread(file_path)
            
            # 1. Extract pixel data
            # Assuming a 3D volume, shape (num_slices, height, width)
            volume = dicom_data.pixel_array
            
            if volume.ndim == 3:
                # Extract the specific slice
                image_slice = volume[SLICE_INDEX, :, :]
            elif volume.ndim == 2:
                # It's already a 2D image
                image_slice = volume
            else:
                print(f"Skipping file {file_path}: unexpected dimensions {volume.ndim}")
                continue

            # 2. Normalize and convert to 8-bit for resizing
            # (This step may need adjustment based on your DICOM pixel range)
            image_normalized = cv2.normalize(image_slice, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            
            # 3. Resize to VGG16 input size (224x224)
            image_resized = cv2.resize(image_normalized, (IMG_SIZE, IMG_SIZE))
            
            # 4. Convert grayscale to 3-channel (RGB)
            image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_GRAY2RGB)
            
            images.append(image_rgb)
            labels.append(label)
            
        except Exception as e:
            print(f"Error processing file {file_path}: {e}")
            
    # Convert lists to NumPy arrays
    # Normalize pixel values to [0, 1] for the neural network
    X = np.array(images, dtype=np.float32) / 255.0
    y = np.array(labels, dtype=np.int32)
    
    return X, y

# --- Load your data ---
# Set this to the path of your "DATA" folder
DATA_DIRECTORY = "./DATA" 
X_data, y_data = load_data(DATA_DIRECTORY)

print(f"Data loaded. X shape: {X_data.shape}, y shape: {y_data.shape}")

# --- Split the data into training and testing sets ---
# Using an 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X_data, y_data, test_size=0.2, random_state=42, stratify=y_data
)

print(f"Training data: {X_train.shape}, {y_train.shape}")
print(f"Testing data: {X_test.shape}, {y_test.shape}")


import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.optimizers import Adam

# 1. Load the base VGG16 model (pre-trained on ImageNet)
# include_top=False means we don't include the final classification layer
base_model = VGG16(weights='imagenet', include_top=False, 
                   input_shape=(IMG_SIZE, IMG_SIZE, 3))

# 2. Freeze the layers of the base model so we only train our new layers
for layer in base_model.layers:
    layer.trainable = False

# 3. Add our custom classification head
x = base_model.output
x = GlobalAveragePooling2D()(x)  # Pool the features
x = Dense(128, activation='relu')(x) # A fully-connected layer
x = Dropout(0.5)(x)                  # Dropout for regularization
# The final output layer: 1 neuron with sigmoid activation for binary (PD/control)
predictions = Dense(1, activation='sigmoid')(x) 

# 4. Create the final model
model = Model(inputs=base_model.input, outputs=predictions)

# 5. Compile the model
model.compile(optimizer=Adam(learning_rate=0.0001), 
              loss='binary_crossentropy', 
              metrics=['accuracy'])

model.summary()


# Train the model
print("--- Starting Model Training ---")
history = model.fit(
    X_train,
    y_train,
    batch_size=32,
    epochs=25,  # You can tune this
    validation_data=(X_test, y_test)
)

print("--- Training Complete ---")

# Evaluate the model on the test set
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# You can save your trained model
# model.save("pd_vgg16_classifier.h5")


