
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class PreprocessingPipeline:

    def __init__(self, target_column):
        self.target_column = target_column
        self.scaler = StandardScaler()

    def process(self, df: pd.DataFrame):

        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]

        X_scaled = self.scaler.fit_transform(X)

        return train_test_split(X_scaled, y, test_size=0.2, random_state=42)
