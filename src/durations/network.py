"""Es. 5 - Rete neurale che prevede la durata di un job."""

from __future__ import annotations

import torch
from torch import nn


class DurationNet(nn.Module):
    """Dalle caratteristiche di un job (n_features numeri) alla durata prevista.

    Input:  tensore (batch, n_features)
    Output: tensore (batch,) con la durata prevista in minuti
    """

    def __init__(self, n_features: int):
        super().__init__()
        raise NotImplementedError("es. 5: architettura della rete")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("es. 5: forward")


def train(model: DurationNet, train_data, val_data, **options) -> dict:
    """Addestra il modello e restituisce le curve di loss (train e validation) per i grafici.

    Da decidere: preprocessing delle caratteristiche (gpu_type è una categoria,
    le altre hanno scale molto diverse), loss, ottimizzatore, epoche.
    """
    raise NotImplementedError("es. 5: addestramento")


def predict_minutes(model: DurationNet, features) -> list[float]:
    """Durate previste, in minuti, per le caratteristiche date."""
    raise NotImplementedError("es. 5: previsione")
