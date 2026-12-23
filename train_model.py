
import joblib
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()

X = iris.data
y = iris.target

model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

model.fit(X, y)

joblib.dump(model, "iris_model.joblib")

print("Model trained and saved successfully!")
print("Saved file: iris_model.joblib")
