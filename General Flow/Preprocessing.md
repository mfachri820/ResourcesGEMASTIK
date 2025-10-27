Perfect — let’s start with **Point 2 (Preprocessing)** from your Data Mining Cheat Sheet.
We’ll go deep: all the **core syntax, methods, and common code examples** for **data preprocessing in Python (pandas + scikit-learn)**.

---

## 🧩 1. Overview of Preprocessing

Preprocessing transforms **raw data → model-ready data**.
Main stages:

* **Handling missing data**
* **Encoding categorical variables**
* **Scaling and normalization**
* **Outlier handling**
* **Feature transformation (log, boxcox, polynomial, etc.)**
* **Pipeline integration**

We’ll cover each with code.

---

## 🧼 2. Handling Missing Data

### **Using pandas**

```python
import pandas as pd
import numpy as np

df = pd.DataFrame({
    'Age': [25, np.nan, 30, 22],
    'Salary': [50000, 54000, np.nan, 48000],
    'City': ['Jakarta', 'Bandung', np.nan, 'Jakarta']
})

# Check missing values
df.isnull().sum()

# Drop missing rows or columns
df.dropna()              # Drop any row with missing value
df.dropna(axis=1)        # Drop columns with missing values

# Fill missing values
df['Age'].fillna(df['Age'].mean(), inplace=True)
df['City'].fillna('Unknown', inplace=True)

# Conditional imputation
df['Salary'] = df['Salary'].fillna(df.groupby('City')['Salary'].transform('mean'))
```

### **Using scikit-learn Imputer**

```python
from sklearn.impute import SimpleImputer

num_imputer = SimpleImputer(strategy='mean')
cat_imputer = SimpleImputer(strategy='most_frequent')

X_num = df[['Age', 'Salary']]
X_cat = df[['City']]

X_num_imputed = num_imputer.fit_transform(X_num)
X_cat_imputed = cat_imputer.fit_transform(X_cat)
```

**Other strategies:**

* `median` (robust to outliers)
* `constant` (e.g., `fill_value=0`)

---

## 🏷️ 3. Encoding Categorical Variables

### **Label Encoding**

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['City_encoded'] = le.fit_transform(df['City'])
```

✅ **Use when** categorical values are **ordinal or tree-based models** (RF, XGB).

---

### **One-Hot Encoding**

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded = encoder.fit_transform(df[['City']])
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(['City']))
df = pd.concat([df, encoded_df], axis=1)
```

✅ **Use when** categorical features are **nominal** and for **linear models**.

---

### **pandas Shortcut**

```python
pd.get_dummies(df, columns=['City'], drop_first=True)
```

---

## 📏 4. Scaling & Normalization

### **Standardization (Z-score)**

Centers data to mean=0, std=1.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[['Age', 'Salary']])
```

✅ For algorithms assuming normal distribution (e.g., Logistic Regression, KNN, PCA, SVM).

---

### **Min-Max Scaling**

Scales to [0, 1] range.

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(df[['Age', 'Salary']])
```

✅ For algorithms based on distance or bounded features (e.g., Neural Networks).

---

### **Robust Scaling**

Uses median and IQR, robust to outliers.

```python
from sklearn.preprocessing import RobustScaler

scaler = RobustScaler()
X_scaled = scaler.fit_transform(df[['Age', 'Salary']])
```

---

### **Normalization (Vector Length = 1)**

Useful for text embeddings, KNN, cosine similarity.

```python
from sklearn.preprocessing import Normalizer

normalizer = Normalizer(norm='l2')
X_norm = normalizer.fit_transform(df[['Age', 'Salary']])
```

---

## 🔄 5. Transformations

### **Log Transform**

```python
import numpy as np
df['Salary_log'] = np.log1p(df['Salary'])  # handles 0 safely
```

### **Box-Cox Transform**

(Stabilize variance, make data more normal)

```python
from scipy.stats import boxcox

df['Salary_bc'], _ = boxcox(df['Salary'] + 1)
```

### **Power Transform**

(scikit-learn built-in)

```python
from sklearn.preprocessing import PowerTransformer

pt = PowerTransformer(method='yeo-johnson')
df[['Age', 'Salary']] = pt.fit_transform(df[['Age', 'Salary']])
```

---

## 📊 6. Outlier Handling

### **IQR Method**

```python
Q1 = df['Salary'].quantile(0.25)
Q3 = df['Salary'].quantile(0.75)
IQR = Q3 - Q1

df_filtered = df[(df['Salary'] >= Q1 - 1.5 * IQR) & (df['Salary'] <= Q3 + 1.5 * IQR)]
```

### **Z-score Method**

```python
from scipy import stats
df_filtered = df[(np.abs(stats.zscore(df[['Salary']])) < 3).all(axis=1)]
```

---

## 🧱 7. Feature Generation & Polynomial Features

```python
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2, include_bias=False)
poly_features = poly.fit_transform(df[['Age', 'Salary']])
```

✅ Useful for capturing nonlinear relationships.

---

## ⚙️ 8. Pipelines & ColumnTransformer (combine all)

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

numeric_features = ['Age', 'Salary']
categorical_features = ['City']

numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numeric_features),
    ('cat', categorical_pipeline, categorical_features)
])

X_preprocessed = preprocessor.fit_transform(df)
```

✅ Combine preprocessing steps cleanly — easy to save, reuse, and avoid leakage.

---

## 🧩 9. Saving Preprocessing Pipelines

```python
import joblib
joblib.dump(preprocessor, 'preprocessor.pkl')
# later
preprocessor = joblib.load('preprocessor.pkl')
```

---

## 🧠 10. Practical Tips

* Always `fit` preprocessing on **training data only**, then `transform` both train & test.
* Use **Pipelines** to avoid leakage.
* Keep original data (`df_raw`) for traceability.
* `StandardScaler` before **PCA**, **KNN**, **SVM**.
* Avoid over-encoding high-cardinality features — use **target encoding** instead.
* Always recheck `dtype` before applying transformations.

---

Would you like the **next section (Feature Selection & Dimensionality Reduction)** next,
or should I expand this one further with **advanced encoders (TargetEncoder, FrequencyEncoder, KNNImputer, QuantileTransformer, etc.)**?
