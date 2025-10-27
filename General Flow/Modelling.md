Awesome 🔥 — we’re now moving to the **next step of your Data Mining Cheat Sheet**:

---

# 🤖 **Supervised Modeling (Classification & Regression)**

This is where preprocessed and selected features are used to **train predictive models**.
We’ll cover syntax, logic, and examples for both **classification** and **regression**.

---

## 🧩 1. Overview

| Category           | Goal                      | Example Outputs              |
| ------------------ | ------------------------- | ---------------------------- |
| **Classification** | Predict discrete classes  | Spam / Not Spam, Pass / Fail |
| **Regression**     | Predict continuous values | Price, Sales, Age            |

Workflow:

1. Split data → Train/Test
2. Choose algorithm
3. Fit model
4. Predict + Evaluate
5. Tune hyperparameters

---

## ⚙️ 2. Data Splitting

Always start by splitting your data.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y  # stratify for classification
)
```

---

## 🧠 3. Classification Models

### **Logistic Regression**

Best baseline model for classification.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))
```

✅ Use when features are scaled & relationships are mostly linear.

---

### **Decision Tree**

```python
from sklearn.tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(max_depth=5, random_state=42)
tree.fit(X_train, y_train)
y_pred = tree.predict(X_test)
```

✅ Interpretable, works with mixed data, no scaling needed.

---

### **Random Forest**

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
```

✅ Robust, handles nonlinearities, reduces overfitting of single trees.

---

### **XGBoost / LightGBM / CatBoost**

```python
from xgboost import XGBClassifier

xgb = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    random_state=42
)
xgb.fit(X_train, y_train)
```

✅ Fast, accurate, handles missing data.
**Alternatives:**
`lightgbm.LGBMClassifier()` / `catboost.CatBoostClassifier()`.

---

### **Support Vector Machine (SVM)**

```python
from sklearn.svm import SVC

svm = SVC(kernel='rbf', C=1, gamma='scale')
svm.fit(X_train, y_train)
```

✅ Works well on small datasets and non-linear boundaries.

---

### **k-Nearest Neighbors (kNN)**

```python
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
```

✅ No training time, but sensitive to scaling and large datasets.

---

### **Naive Bayes**

```python
from sklearn.naive_bayes import GaussianNB

nb = GaussianNB()
nb.fit(X_train, y_train)
```

✅ Fast, simple, performs well on text or independent features.

---

## 📈 4. Regression Models

### **Linear Regression**

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

reg = LinearRegression()
reg.fit(X_train, y_train)

y_pred = reg.predict(X_test)
print(mean_absolute_error(y_test, y_pred))
```

✅ Good baseline, interpretable.

---

### **Ridge / Lasso / ElasticNet**

```python
from sklearn.linear_model import Ridge, Lasso, ElasticNet

ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.01)
elastic = ElasticNet(alpha=0.1, l1_ratio=0.5)

ridge.fit(X_train, y_train)
```

✅ L1 (Lasso) performs feature selection, L2 (Ridge) stabilizes coefficients.

---

### **Decision Tree Regressor**

```python
from sklearn.tree import DecisionTreeRegressor

tree = DecisionTreeRegressor(max_depth=5)
tree.fit(X_train, y_train)
```

✅ Works with mixed types, nonlinear relationships.

---

### **Random Forest Regressor**

```python
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
```

✅ Powerful, low tuning required, reduces overfitting.

---

### **Gradient Boosting / XGBoost / LightGBM / CatBoost**

```python
from xgboost import XGBRegressor

xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5)
xgb.fit(X_train, y_train)
```

✅ State-of-the-art for tabular regression.

---

### **Support Vector Regression**

```python
from sklearn.svm import SVR

svr = SVR(kernel='rbf', C=1, epsilon=0.1)
svr.fit(X_train, y_train)
```

✅ Great for small datasets, sensitive to feature scaling.

---

## 🔄 5. Cross-Validation

Ensure your model generalizes well.

```python
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(scores.mean())
```

---

## 🔧 6. Hyperparameter Tuning

### **Grid Search**

```python
from sklearn.model_selection import GridSearchCV

params = {'max_depth': [3, 5, 7], 'n_estimators': [100, 200]}
grid = GridSearchCV(rf, params, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)

print(grid.best_params_)
```

### **Randomized Search**

```python
from sklearn.model_selection import RandomizedSearchCV

from scipy.stats import randint
params = {'max_depth': randint(3, 10), 'n_estimators': randint(50, 300)}

rand = RandomizedSearchCV(rf, params, n_iter=10, cv=3, random_state=42)
rand.fit(X_train, y_train)
```

---

## 🧮 7. Model Saving & Loading

```python
import joblib

joblib.dump(model, 'model.pkl')
model = joblib.load('model.pkl')
```

---

## 💡 8. Quick Tips

* Always scale data for **distance-based** or **regularized** models (SVM, KNN, LR).
* For trees & ensembles → scaling unnecessary.
* Prefer ensemble models (RF, XGB, LGBM) for tabular data.
* Always use **cross-validation** before trusting test accuracy.
* Keep a **baseline model** (e.g., mean prediction or DummyClassifier).

---

Next step choices 👇
1️⃣ **Unsupervised Learning (Clustering & Association Rules)**
2️⃣ **Model Evaluation & Metrics (Confusion Matrix, AUC, etc.)**
3️⃣ **Model Interpretability (Feature Importance, SHAP, etc.)**

Which one should we build next for your cheat sheet?
