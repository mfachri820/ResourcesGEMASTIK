Perfect 👍 let’s continue your **Data Mining Cheat Sheet** with the next section:

---

# 🎯 **Feature Selection & Dimensionality Reduction**

After preprocessing, the next step is to **reduce noise, redundancy, and irrelevant features** — keeping only what matters.
We’ll cover all main types with syntax and code examples.

---

## 🧩 1. Types of Feature Selection

| Type                 | Description                                | Examples                              |
| -------------------- | ------------------------------------------ | ------------------------------------- |
| **Filter methods**   | Select features based on statistical tests | correlation, chi², ANOVA              |
| **Wrapper methods**  | Use model performance to pick best subset  | RFE, stepwise                         |
| **Embedded methods** | Model-internal selection                   | L1/L2 regularization, tree importance |

---

## 🔍 2. Filter Methods

### **Correlation-based Selection**

Remove highly correlated (redundant) features.

```python
import pandas as pd

corr_matrix = df.corr().abs()
upper = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)
to_drop = [column for column in upper.columns if any(upper[column] > 0.9)]
df_reduced = df.drop(columns=to_drop)
```

✅ Keep only one feature among highly correlated ones.

---

### **Chi-Squared Test (for categorical features)**

Tests independence between categorical feature and target.

```python
from sklearn.feature_selection import chi2, SelectKBest

X = df[['feature1', 'feature2', 'feature3']]
y = df['target']

selector = SelectKBest(score_func=chi2, k=2)
X_new = selector.fit_transform(X, y)
selected_features = X.columns[selector.get_support()]
```

---

### **ANOVA F-test (for continuous features)**

Used to test linear dependency between feature and target.

```python
from sklearn.feature_selection import f_classif, SelectKBest

selector = SelectKBest(score_func=f_classif, k=3)
X_new = selector.fit_transform(X, y)
```

---

### **Mutual Information**

Captures non-linear relationships.

```python
from sklearn.feature_selection import mutual_info_classif

mi = mutual_info_classif(X, y)
feature_scores = pd.Series(mi, index=X.columns).sort_values(ascending=False)
```

---

## ⚙️ 3. Wrapper Methods

### **Recursive Feature Elimination (RFE)**

Iteratively removes least important features using a model.

```python
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
rfe = RFE(model, n_features_to_select=5)
X_rfe = rfe.fit_transform(X, y)

selected = X.columns[rfe.support_]
```

✅ Works best when model is fast to train (like LR, SVM, tree).

---

### **Sequential Feature Selection (SFS)**

Adds/removes features step-by-step using model score.

```python
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
sfs = SequentialFeatureSelector(model, n_features_to_select=5, direction='forward')
sfs.fit(X, y)

selected = X.columns[sfs.get_support()]
```

---

## 🏗️ 4. Embedded Methods

### **Lasso (L1 Regularization)**

L1 penalty shrinks some coefficients to 0 → feature elimination.

```python
from sklearn.linear_model import LassoCV

model = LassoCV(cv=5)
model.fit(X, y)

importance = pd.Series(np.abs(model.coef_), index=X.columns)
selected = importance[importance > 0].index
```

---

### **Tree-based Feature Importance**

Tree models give built-in importance scores.

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X, y)

importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values(ascending=False).head(10)
```

✅ Robust, handles non-linearity, works with mix of data types.

---

## 📉 5. Dimensionality Reduction Techniques

### **Principal Component Analysis (PCA)**

Transforms correlated features → uncorrelated components (variance-based).

```python
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print(pca.explained_variance_ratio_)
plt.bar(range(1, len(pca.explained_variance_ratio_)+1), pca.explained_variance_ratio_)
```

✅ Keep enough components to retain ~95% variance:

```python
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X)
```

---

### **Linear Discriminant Analysis (LDA)**

Supervised reduction — maximizes class separability.

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

lda = LDA(n_components=2)
X_lda = lda.fit_transform(X, y)
```

---

### **t-SNE (for visualization only)**

Non-linear reduction, good for cluster visualization.

```python
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

X_embedded = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X)
plt.scatter(X_embedded[:,0], X_embedded[:,1], c=y)
```

---

### **UMAP**

Fast modern alternative to t-SNE.

```python
import umap

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1)
X_umap = reducer.fit_transform(X)
```

---

## 🧠 6. Feature Selection in Pipelines

Combine preprocessing + selection + model neatly:

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('select', SelectKBest(score_func=f_classif, k=5)),
    ('model', LogisticRegression())
])

pipeline.fit(X_train, y_train)
```

---

## 💡 7. Practical Tips

* Always **fit feature selection on training data** only.
* Too many correlated features can **hurt model generalization**.
* PCA is **unsupervised**, while LDA is **supervised**.
* For **tree-based models**, scaling isn’t needed — focus on importance scores.
* Use `Pipeline` to prevent **data leakage** when combining with preprocessing.

---

Next step options:
1️⃣ **Supervised Modeling (Classification & Regression)**
2️⃣ **Unsupervised Learning (Clustering, Association Rules)**
3️⃣ **Model Evaluation & Metrics**

Which one do you want to build next in the cheat sheet?
