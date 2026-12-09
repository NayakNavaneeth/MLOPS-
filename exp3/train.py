import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
)
import mlflow.sklearn as mlflow_sklearn

# Hyperparameters from the command line (defaults if not given)
C = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
MAX_ITER = int(sys.argv[2]) if len(sys.argv) > 2 else 200

# 1. Load data and split
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Point MLflow at a local SQLite database and name the experiment
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("exp2-logistic-regression")

with mlflow.start_run(run_name=f"logreg_C={C}"):
    # 3. Train
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=MAX_ITER))
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # 4. Log parameters
    mlflow.log_param("C", C)
    mlflow.log_param("max_iter", MAX_ITER)
    mlflow.log_param("test_size", 0.2)

    # 5. Log metrics
    mlflow.log_metric("accuracy", float(accuracy_score(y_test, y_pred)))
    mlflow.log_metric("precision", float(precision_score(y_test, y_pred)))
    mlflow.log_metric("recall", float(recall_score(y_test, y_pred)))
    mlflow.log_metric("f1", float(f1_score(y_test, y_pred)))

    # 6. Log artifacts: a plot and the trained model
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.savefig("confusion_matrix.png")
    plt.close()
    mlflow.log_artifact("confusion_matrix.png")
    mlflow_sklearn.log_model(model, name="model", serialization_format="cloudpickle")

    print(f"C={C}  accuracy={accuracy_score(y_test, y_pred):.4f}")
