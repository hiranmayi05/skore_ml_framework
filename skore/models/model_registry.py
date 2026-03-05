
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

def get_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=500),
        "random_forest": RandomForestClassifier(),
        "svm": SVC()
    }
