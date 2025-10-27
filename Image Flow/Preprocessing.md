Perfect 👌 — let’s now focus on a **dedicated section for “Image (Citra) Dataset Preprocessing”** —
that is, everything you do *before* modeling or feature extraction.

This will be your **Data Mining Citra Preprocessing Cheat Sheet**, showing every essential transformation step, syntax, and examples (both for deep learning and classical ML workflows).

---

# 🧼 **Image (Citra) Dataset Preprocessing Cheat Sheet**

---

## 📦 1. Load Images

### **Using OpenCV (Manual Control)**

```python
import cv2
import os
import numpy as np

images = []
labels = []

for label in ['cat', 'dog']:
    path = f'dataset/train/{label}'
    for file in os.listdir(path):
        img = cv2.imread(os.path.join(path, file))
        if img is not None:
            img = cv2.resize(img, (224, 224))  # resize all to 224x224
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
            labels.append(label)

X = np.array(images)
y = np.array(labels)
print(X.shape, y.shape)
```

✅ Manual control over every step (good for experimentation or feature extraction).

---

### **Using TensorFlow**

```python
from tensorflow.keras.preprocessing import image_dataset_from_directory

train_ds = image_dataset_from_directory(
    'dataset/train',
    image_size=(224, 224),
    batch_size=32
)
```

✅ Automatically assigns labels from folder names.

---

## 🧠 2. Image Normalization

Convert pixel values from `[0, 255]` → `[0, 1]` (or `[-1, 1]` for some models).

```python
X = X.astype('float32') / 255.0
```

> ⚠️ Neural networks are very sensitive to scale — always normalize images before feeding them into CNNs.

---

## ⚙️ 3. Resizing & Shape Standardization

All images in a dataset must have the same width × height × channels.

```python
import cv2

resized = cv2.resize(img, (224, 224))  # width=224, height=224
```

✅ Common target sizes:

| Model            | Input Size               |
| ---------------- | ------------------------ |
| VGG16 / ResNet50 | 224×224                  |
| InceptionV3      | 299×299                  |
| EfficientNet-B0  | 224×224                  |
| Custom CNN       | Flexible (e.g., 128×128) |

---

## 🧾 4. Color Conversion

| Task            | Conversion           | Example                                        |
| --------------- | -------------------- | ---------------------------------------------- |
| RGB → Grayscale | `cv2.COLOR_BGR2GRAY` | `gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` |
| BGR → RGB       | `cv2.COLOR_BGR2RGB`  | `rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`   |

✅ Grayscale = simpler models, faster training.
✅ RGB = required for pretrained CNNs.

---

## 🧩 5. Noise Reduction & Smoothing

### **Gaussian Blur**

```python
blur = cv2.GaussianBlur(img, (5, 5), 0)
```

### **Median Blur (salt-and-pepper noise)**

```python
blur = cv2.medianBlur(img, 3)
```

### **Bilateral Filter (preserves edges)**

```python
filtered = cv2.bilateralFilter(img, 9, 75, 75)
```

---

## 🔦 6. Contrast & Brightness Adjustment

### **Histogram Equalization (for grayscale)**

```python
equalized = cv2.equalizeHist(gray)
```

### **CLAHE (Adaptive Equalization)**

```python
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
equalized = clahe.apply(gray)
```

### **Brightness/Contrast Formula**

```python
alpha = 1.2  # contrast (1.0 = original)
beta = 15    # brightness (+ means brighter)
adjusted = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
```

---

## 🧾 7. Image Cropping & ROI (Region of Interest)

Focus on specific parts of the image.

```python
roi = img[y1:y2, x1:x2]
```

✅ Often used in object detection and segmentation tasks.

---

## 🎨 8. Data Augmentation (Offline or Online)

Increases dataset diversity to avoid overfitting.

### **Keras Example**

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=25,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

datagen.fit(X)
```

### **PyTorch Example**

```python
from torchvision import transforms

transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor()
])
```

---

## 🧮 9. Edge Detection (for classical image mining)

Used in object boundary detection or preprocessing for shape analysis.

```python
edges = cv2.Canny(gray, 100, 200)
```

---

## 🔍 10. Morphological Operations

Useful for removing noise or refining object shapes.

```python
kernel = np.ones((3,3), np.uint8)

# Erosion (remove white noise)
erosion = cv2.erode(img, kernel, iterations=1)

# Dilation (expand bright regions)
dilation = cv2.dilate(img, kernel, iterations=1)

# Opening = Erosion + Dilation
opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
```

---

## 📊 11. Feature Extraction for Classical Models

Convert each image into feature vectors for SVM, RandomForest, etc.

### **Flatten pixels (simple)**

```python
X_flat = X.reshape(len(X), -1)
```

### **Histogram of Oriented Gradients (HOG)**

```python
from skimage.feature import hog
features, hog_img = hog(gray, orientations=9, pixels_per_cell=(8,8),
                        cells_per_block=(2,2), visualize=True)
```

### **Color Histogram**

```python
hist = cv2.calcHist([img], [0, 1, 2], None, [8,8,8], [0,256,0,256,0,256])
hist = cv2.normalize(hist, hist).flatten()
```

---

## 💾 12. Save & Reuse Preprocessed Data

Save your preprocessed image arrays for faster reuse.

```python
np.save('X_images.npy', X)
np.save('y_labels.npy', y)
```

Later:

```python
X = np.load('X_images.npy')
y = np.load('y_labels.npy')
```

---

## 💡 13. Quick Summary Table

| Step            | Goal               | Common Function          |
| --------------- | ------------------ | ------------------------ |
| Resize          | Unify size         | `cv2.resize`             |
| Normalize       | Scale pixels       | `/ 255.0`                |
| Denoise         | Reduce noise       | `cv2.GaussianBlur`       |
| Equalize        | Adjust contrast    | `cv2.equalizeHist`       |
| Augment         | Expand dataset     | `ImageDataGenerator`     |
| Convert         | RGB ↔ Grayscale    | `cv2.cvtColor`           |
| Detect edges    | Extract structure  | `cv2.Canny`              |
| Feature extract | Convert to vectors | `hog`, `color histogram` |

---

## 🧠 Best Practices

* Always resize & normalize before training.
* Save preprocessing pipelines (same process for train & test).
* Use data augmentation if dataset < 10k images.
* Convert color only if needed (RGB for CNNs, grayscale for edge features).
* For non-deep learning, extract features (HOG, LBP, color histogram).

---

Would you like me to continue next with:
1️⃣ **Image Feature Extraction (handcrafted + CNN embeddings)**, or
2️⃣ **Unsupervised Image Mining (clustering & similarity search)** next?
