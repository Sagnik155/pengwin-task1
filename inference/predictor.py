"""Prediction utilities."""

import torch


class Predictor:
    """Simple prediction wrapper."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    def predict(self, image: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            return self.model(image)
