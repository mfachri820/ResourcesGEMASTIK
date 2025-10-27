Nice — you’re shifting focus to **citra (image) datasets**, right?
Perfect move — data mining on image data follows a slightly different pipeline than tabular data.

Let’s add a dedicated **section for “Image (Citra) Data Preprocessing & Modeling”** to your cheat sheet.
Here’s a full breakdown of everything you should know — from reading image datasets, preprocessing, feature extraction, to model training.

---

# 🖼️ **Citra (Image) Data — Preprocessing & Modeling Cheat Sheet**

---

## 📥 1. Importing & Loading Image Data

### **Option A — From Local Directory (using TensorFlow / Keras)**

Automatically labels subfolders by name:

```python
from tensorflow.keras.preprocessing import image_dataset_from_directory

train_ds = image_dataset_from_directory(
    'dataset/train',
    image_size=(224, 224),
    batch_size=32
)
val_ds = image_dataset_from_directory(
    'dataset/val',
    image_size=(224, 224),
    batch_size=32
)
```

✅ Folder structure:

```
dataset/
 ├── train/
 │   ├── cat/
 │   └── dog/
 └── val/
     ├── cat/
     └── dog/
```

---

### **Option B — Using OpenCV / Pillow**

```python
import cv2
import numpy as np
import os

path = 'dataset/train/cat'
images = []

for file in os.listdir(path):
    img = cv2.imread(os.path.join(path, file))
    img = cv2.resize(img, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    images.append(img)

images = np.array(images)
print(images.shape)
```

---

### **Option C — Using PyTorch DataLoader**

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

train_data = datasets.ImageFolder('dataset/train', transform=transform)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
```

---

## 🧼 2. Image Preprocessing Techniques

### **Resizing**

```python
img = cv2.resize(img, (224, 224))
```

### **Normalization**

Scale pixel values [0, 255] → [0, 1] for neural networks.

```python
img = img / 255.0
```

### **Grayscale Conversion**

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
```

### **Histogram Equalization (contrast enhancement)**

```python
equalized = cv2.equalizeHist(gray)
```

### **Noise Removal**

```python
blur = cv2.GaussianBlur(img, (5,5), 0)
```

### **Edge Detection**

```python
edges = cv2.Canny(gray, 100, 200)
```

---

## 🔄 3. Data Augmentation (Improve Robustness)

### **Keras Example**

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)

datagen.fit(images)
```

### **PyTorch Example**

```python
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.ToTensor()
])
```

✅ Helps prevent overfitting, increases dataset diversity.

---

## 🔍 4. Feature Extraction (Classical Data Mining)

If you’re not using deep learning, extract *handcrafted features* from each image.

### **Histogram of Oriented Gradients (HOG)**

```python
from skimage.feature import hog

features, hog_image = hog(gray, orientations=9, pixels_per_cell=(8,8),
                          cells_per_block=(2,2), visualize=True)
```

### **Color Histogram**

```python
hist = cv2.calcHist([img], [0,1,2], None, [8,8,8], [0,256,0,256,0,256])
hist = cv2.normalize(hist, hist).flatten()
```

### **Local Binary Pattern (LBP)**

```python
from skimage.feature import local_binary_pattern

lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
```

✅ Combine extracted features → feed into classical models (SVM, RF, etc.)

---

## 🤖 5. Modeling — Deep Learning (CNN-based)

### **Simple CNN Example**

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # binary classification
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(train_ds, validation_data=val_ds, epochs=10)
```

---

### **Transfer Learning (Feature Extraction from Pretrained Model)**

```python
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten

base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224,224,3))
for layer in base_model.layers:
    layer.trainable = False  # freeze

x = Flatten()(base_model.output)
x = Dense(128, activation='relu')(x)
output = Dense(2, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
```

✅ Fast, effective for small datasets.

---

### **Feature Extraction for Traditional ML**

Extract CNN features, then feed into ML model:

```python
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
from sklearn.svm import SVC

cnn = ResNet50(weights='imagenet', include_top=False, pooling='avg')
features = cnn.predict(preprocess_input(images))
svm = SVC(kernel='linear')
svm.fit(features, y)
```

---

## 📊 6. Evaluation Metrics for Image Tasks

| Task                 | Metrics                         | Function                                    |
| -------------------- | ------------------------------- | ------------------------------------------- |
| Classification       | Accuracy, Precision, Recall, F1 | `sklearn.metrics.classification_report`     |
| Segmentation         | IoU, Dice Coefficient           | Custom or `torchmetrics`                    |
| Regression (quality) | MAE, RMSE                       | `mean_absolute_error`, `mean_squared_error` |

Example:

```python
from sklearn.metrics import classification_report, confusion_matrix

print(classification_report(y_true, y_pred))
print(confusion_matrix(y_true, y_pred))
```

---

## 💾 7. Saving Models

```python
model.save('cnn_model.h5')
# Later:
from tensorflow.keras.models import load_model
model = load_model('cnn_model.h5')
```

---

## 💡 8. Practical Tips

* Normalize images to `[0,1]` or `[-1,1]`.
* Resize all images to same dimensions.
* Augmentation is **essential** for small datasets.
* Start with **transfer learning** (ResNet, EfficientNet) if data < 10k images.
* Convert CNN output → feature vectors for classical models (SVM, RF).
* Keep label mappings consistent (`ImageFolder` handles this automatically).

---

Would you like the next section to continue to **unsupervised image mining (clustering / similarity / feature extraction using embeddings)** —
or should we proceed to **model evaluation & metrics (general)** next?
