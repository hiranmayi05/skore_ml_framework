
from skore.evaluation.metrics import evaluate_model

class ExperimentRunner:

    def __init__(self, models):
        self.models = models

    def run(self, X_test, y_test):

        results = {}

        for name, model in self.models.items():
            metrics = evaluate_model(model, X_test, y_test)
            results[name] = metrics

        return results
