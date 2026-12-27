import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

engine = create_engine("postgresql+psycopg://postgres:devpassword@localhost:5432/training")
df = pd.read_sql("SELECT text, target FROM tweets", engine)

# 1. Split into training and validation sets, as in the Kaggle course
train_text, val_text, train_y, val_y = train_test_split(
    df["text"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
)

# 2. Turn text into word counts. Fit the vocabulary on the training
#    tweets only, then apply the same vocabulary to the validation tweets.
vectorizer = CountVectorizer(max_features=5000)
train_X = vectorizer.fit_transform(train_text)
val_X = vectorizer.transform(val_text)

# 3. Decision tree: test several sizes, as in the course
def get_accuracy(max_leaf_nodes):
    model = DecisionTreeClassifier(max_leaf_nodes=max_leaf_nodes, random_state=0)
    model.fit(train_X, train_y)
    train_acc = accuracy_score(train_y, model.predict(train_X))
    val_acc = accuracy_score(val_y, model.predict(val_X))
    print(f"Leaves: {max_leaf_nodes:>5}  train: {train_acc:.3f}  validation: {val_acc:.3f}")
    return val_acc

scores = {n: get_accuracy(n) for n in [10, 50, 250, 1000, 5000]}
best_size = max(scores, key=scores.get)
print(f"Best tree size: {best_size}, validation accuracy {scores[best_size]:.3f}")

# 4. Random forest, as in the course
forest = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
forest.fit(train_X, train_y)
forest_acc = accuracy_score(val_y, forest.predict(val_X))
print(f"Random forest validation accuracy: {forest_acc:.3f}")