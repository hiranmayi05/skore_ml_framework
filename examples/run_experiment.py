
import pandas as pd
from sklearn.datasets import load_breast_cancer

from skore.pipelines.preprocessing import PreprocessingPipeline
from skore.models.model_registry import get_models
from skore.models.trainer import ModelTrainer
from skore.experiments.experiment_runner import ExperimentRunner
from skore.utils.logger import log_results

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

pipeline = PreprocessingPipeline("target")

X_train, X_test, y_train, y_test = pipeline.process(df)

models = get_models()

trainer = ModelTrainer(models)
trained_models = trainer.train(X_train, y_train)

runner = ExperimentRunner(trained_models)

results = runner.run(X_test, y_test)

print("Experiment Results:", results)

log_results(results)
