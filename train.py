import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os

# Load dataset
df = pd.read_csv("dataset/spam.csv", encoding="latin-1")

# Some versions of the dataset have unnamed extra columns, drop them
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Encode labels
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# Split
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label_num'], test_size=0.2, random_state=42
)

# Vectorize
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Test sample
sample = "Congratulations! You have won a free lottery ticket"
sample_vec = vectorizer.transform([sample])
print("\nSample Prediction:")
print("Message:", sample)
print("Result:", "Spam" if model.predict(sample_vec)[0] == 1 else "Ham")

# ✅ Save model and vectorizer
os.makedirs("models", exist_ok=True)
pickle.dump(model, open("models/model.pkl", "wb"))
pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))

print("\n✅ Model and vectorizer saved in 'models/' folder")
