import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

engine = create_engine("postgresql+psycopg://postgres:devpassword@localhost:5432/training")
df = pd.read_sql("SELECT text, target FROM tweets", engine)

X = df["text"]    # features: the tweet text
y = df["target"]  # target: 0 = negative, 4 = positive

# Hold back 20% as a test set. stratify=y keeps the same
# 50/50 balance of sentiments in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")

# Baseline: always predict the most common sentiment in the training set.
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
predictions = baseline.predict(X_test)

print(f"Baseline accuracy: {accuracy_score(y_test, predictions):.3f}")