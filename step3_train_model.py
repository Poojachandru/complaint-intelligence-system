import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

# ----------------------------
# 1. LOAD CLEANED DATA
# ----------------------------
df = pd.read_csv("data/complaints.csv")

# ----------------------------
# 2. SELECT FEATURES/TARGET
# ----------------------------
X = df["complaint_text"]          # text input
y = df["product"]                # label to predict

# ----------------------------
# 3. TRAIN/TEST SPLIT
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 4. TEXT TO TF-IDF FEATURES
# ----------------------------
vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ----------------------------
# 5. TRAIN ML MODEL
# ----------------------------
model = LogisticRegression(max_iter=200)
model.fit(X_train_tfidf, y_train)

# ----------------------------
# 6. EVALUATE MODEL
# ----------------------------
y_pred = model.predict(X_test_tfidf)

print("\n===== ACCURACY =====")
print(accuracy_score(y_test, y_pred))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

# ----------------------------
# 7. SAVE MODEL + VECTORIZER
# ----------------------------
joblib.dump(model, "model/product_classifier.joblib")
joblib.dump(vectorizer, "model/tfidf_vectorizer.joblib")

print("\nModel & Vectorizer saved successfully!")
