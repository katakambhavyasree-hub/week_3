import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("week_3/train.csv")

print("First 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

df = df.dropna()

df = df.drop_duplicates()

df["sms"] = df["sms"].str.lower().str.strip()

X = df["sms"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

tfidf = TfidfVectorizer()

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

model = MultinomialNB()

model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

print("\nEvaluation Results")
print("------------------")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

new_sms = [
    "Congratulations! You have won a free prize. Click now!",
    "Hey, are we meeting today at 5 pm?",
    "URGENT! Claim your reward immediately.",
    "Can you send me the class notes?"
]

new_sms_tfidf = tfidf.transform(new_sms)

predictions = model.predict(new_sms_tfidf)

print("\nNew SMS Predictions")
for message, prediction in zip(new_sms, predictions):
    print("\nMessage:", message)

    if prediction == 1:
        print("Prediction: SPAM")
    else:
        print("Prediction: NOT SPAM")