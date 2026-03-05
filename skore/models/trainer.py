
class ModelTrainer:

    def __init__(self, models):
        self.models = models
        self.trained_models = {}

    def train(self, X_train, y_train):

        for name, model in self.models.items():
            model.fit(X_train, y_train)
            self.trained_models[name] = model

        return self.trained_models
