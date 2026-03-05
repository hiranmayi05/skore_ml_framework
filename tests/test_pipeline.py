
import pandas as pd
from sklearn.datasets import load_breast_cancer
from skore.pipelines.preprocessing import PreprocessingPipeline

def test_pipeline():

    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target

    pipeline = PreprocessingPipeline("target")
    X_train, X_test, y_train, y_test = pipeline.process(df)

    assert X_train.shape[0] > 0
