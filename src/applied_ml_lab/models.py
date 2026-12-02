"""CPU model implementations and train-only preprocessing."""

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn


class MLP:
    def __init__(self, *, width, epochs, batch_size, learning_rate, seed):
        self.width = width
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed

    def fit(self, x, y):
        self.scaler = StandardScaler().fit(x)
        x_tensor = torch.from_numpy(self.scaler.transform(x).astype(np.float32))
        y_tensor = torch.from_numpy(y.astype(np.float32))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.network = nn.Sequential(
                nn.Linear(x.shape[1], self.width, device="cpu"),
                nn.ReLU(),
                nn.Linear(self.width, 1, device="cpu"),
            )
        order_rng = torch.Generator(device="cpu").manual_seed(self.seed)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate)
        loss = nn.BCEWithLogitsLoss()
        for _ in range(self.epochs):
            order = torch.randperm(len(x), generator=order_rng, device="cpu")
            for batch in order.split(self.batch_size):
                optimizer.zero_grad(set_to_none=True)
                objective = loss(self.network(x_tensor[batch]).squeeze(1), y_tensor[batch])
                objective.backward()
                optimizer.step()
        self.network.eval()
        return self

    def positive_probability(self, x):
        x_tensor = torch.from_numpy(self.scaler.transform(x).astype(np.float32))
        with torch.inference_mode():
            return self.network(x_tensor).squeeze(1).sigmoid().numpy().astype(np.float64)


def build_model(name, parameters, seed):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(**parameters, random_state=seed))
    if name == "boosting":
        return HistGradientBoostingClassifier(**parameters, random_state=seed)
    if name == "mlp":
        return MLP(**parameters, seed=seed)
    raise ValueError(f"Unknown model {name}")


def predict(model, x):
    if isinstance(model, MLP):
        return model.positive_probability(x)
    return model.predict_proba(x)[:, 1]
