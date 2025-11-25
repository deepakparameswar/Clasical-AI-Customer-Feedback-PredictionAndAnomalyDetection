# -------------------------------
# Customer Feedback Classification + Robust Anomaly Detection
# -------------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import IsolationForest
from scipy import stats
import matplotlib.pyplot as plt
import pickle

# -------------------------------
# 1. Load Dataset
# -------------------------------

file_path = "Customer Feedback ML.csv"  # your CSV
df = pd.read_csv(file_path)

print("\nDataset loaded successfully:")
print(df.head())

# -------------------------------
# 2. Encode Target Column
# -------------------------------

label_encoder = LabelEncoder()
df['Customer Feedback Encoded'] = label_encoder.fit_transform(df['Customer Feedback'])

print("\nLabel Encoding Mapping:")
classes = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
print(classes)

# -------------------------------
# 3. Prepare X and Y
# -------------------------------

X = df[['Gender','Age','Post Code','web access','Annual Income','Service Delay']].values
Y = df['Customer Feedback Encoded'].values

# -------------------------------
# 4. Train/Test Split
# -------------------------------

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.33, random_state=42, stratify=Y
)

# -------------------------------
# 5. Scale Features
# -------------------------------

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# 6. Compare 5 Algorithms
# -------------------------------

models = [
    ('LR', LogisticRegression()),
    ('KNN', KNeighborsClassifier()),
    ('CART', DecisionTreeClassifier()),
    ('NB', GaussianNB()),
    ('SVM', SVC(probability=True))
]

results = []
names = []

print("\nModel Accuracy (10-fold cross validation):")
for name, model in models:
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    cv_results = cross_val_score(model, X_train_scaled, Y_train, cv=kfold, scoring='accuracy')
    results.append(cv_results)
    names.append(name)
    print(f"{name}: {cv_results.mean():.4f} ({cv_results.std():.4f})")

plt.figure(figsize=(10,5))
plt.boxplot(results)
plt.title("Algorithm Comparison")
plt.xticks(range(1,len(names)+1), names)
plt.show()

# -------------------------------
# 7. Train Final Logistic Regression Model
# -------------------------------

final_model = LogisticRegression()
final_model.fit(X_train_scaled, Y_train)

print("\nModel trained successfully.")
print("Coefficients:", final_model.coef_)

# -------------------------------
# 8. Save Model + Scaler + Label Encoder
# -------------------------------

pickle.dump(final_model, open("custFeedbackModel.pkl", "wb"))
pickle.dump(scaler, open("custFeedbackScaler.pkl", "wb"))
pickle.dump(label_encoder, open("custFeedbackLabelEncoder.pkl", "wb"))

print("\nModel, scaler, and encoder saved successfully!")

# -------------------------------
# 9. Load Model and Predict New Inputs
# -------------------------------

model = pickle.load(open("custFeedbackModel.pkl", "rb"))
scaler = pickle.load(open("custFeedbackScaler.pkl", "rb"))
label_encoder = pickle.load(open("custFeedbackLabelEncoder.pkl", "rb"))

# Test inputs (normal and extreme)
Xverify = np.array([
    [1, 24, 8952, 1, 200000, 0],          # normal
    [2, 10, 8152, 1, 1000000000000, 0]    # extreme
])

# Scale
Xverify_scaled = scaler.transform(Xverify)

# Predict
YVerify_prob = model.predict_proba(Xverify_scaled)
YVerify_class = model.predict(Xverify_scaled)
YVerify_labels = label_encoder.inverse_transform(YVerify_class)

print("\nInput Data:")
print(Xverify)
print("\nPredicted Probabilities:")
print(YVerify_prob)
print("\nPredicted Labels:")
print(YVerify_labels)

# -------------------------------
# 10. Robust Anomaly Detection
# -------------------------------

# ---- 10a. Isolation Forest ----
iso = IsolationForest(contamination=0.01, random_state=42, n_estimators=200)
iso.fit(X_train_scaled)
anomaly_flags_iso = iso.predict(Xverify_scaled)  # -1 = anomaly

# ---- 10b. Z-score Method ----
z_scores = np.abs(stats.zscore(np.vstack((X_train_scaled, Xverify_scaled)), axis=0))
anomaly_flags_z = (z_scores > 3).any(axis=1)[-len(Xverify_scaled):]  # last rows = Xverify

# ---- Combine Results ----
for i in range(len(Xverify)):
    messages = []
    if anomaly_flags_iso[i] == -1:
        messages.append("Isolation Forest detected ANOMALY")
    if anomaly_flags_z[i]:
        messages.append("Z-score detected ANOMALY")
    if not messages:
        messages.append("NORMAL")
    print(f"Input {i}: {', '.join(messages)}")
