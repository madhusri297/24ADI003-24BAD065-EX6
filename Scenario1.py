import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# Load dataset (make sure diabetes.csv is in same folder)
data = pd.read_csv(r"C:\Users\THC\Downloads\diabetes_bagging.csv")

# Features and Target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------
# Decision Tree Model
# ----------------------------
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)

# ----------------------------
# Bagging Model
# ----------------------------
bag_model = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=50,
    random_state=42
)

bag_model.fit(X_train, y_train)

bag_pred = bag_model.predict(X_test)
bag_acc = accuracy_score(y_test, bag_pred)

# ----------------------------
# Accuracy Comparison Graph
# ----------------------------
models = ["Decision Tree", "Bagging"]
accuracies = [dt_acc, bag_acc]

plt.figure()
plt.bar(models, accuracies)
plt.title("Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.show()

# ----------------------------
# Confusion Matrix (Bagging)
# ----------------------------
cm = confusion_matrix(y_test, bag_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)

plt.figure()
disp.plot()
plt.title("Confusion Matrix - Bagging")
plt.show()

# Print Accuracy
print("Madhusri S-24BAD065")
print("Decision Tree Accuracy:", dt_acc)
print("Bagging Accuracy:", bag_acc)