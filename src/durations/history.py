"""Es. 5 - Storico dei job passati."""

from __future__ import annotations

import math

# Una riga per job passato. gpu_type è un numero (80 o 24), come Job.gpu_type.
COLUMNS = ["params_m", "dataset_gb", "epochs", "gpu_type", "duration_min"]
FEATURES = ["params_m", "dataset_gb", "epochs", "gpu_type"]
TARGET = "duration_min"
GPU_TYPES = (80, 24)


def sample_features(rng) -> dict:
    """Caratteristiche di un job: dict con le chiavi FEATURES.

    `rng` è un numpy.random.Generator (np.random.default_rng(seed)).
    La usano sia generate_history sia il generatore delle notti (es. 5): è
    l'interfaccia tra le due parti, quindi nome, firma e chiavi non si cambiano.
    Gli intervalli vanno scelti in modo che le durate entrino in una notte di 12 ore.
    """
    raise NotImplementedError("es. 5: caratteristiche di un job")


def true_minutes(features: dict, rng) -> float:
    """Durata reale in minuti: la formula (con rumore) che la rete dovrà imparare.

    Va descritta nella relazione. Interfaccia condivisa come sample_features.
    """
    raise NotImplementedError("es. 5: formula della durata")


def generate_history(n: int = 2000, seed: int = 0):
    """DataFrame pandas con n job passati e le colonne COLUMNS.

    Ogni riga: features = sample_features(rng), duration_min = true_minutes(features, rng).
    """
    raise NotImplementedError("es. 5: storico dei job")


def minutes_to_slots(minutes: float, slot_minutes: int = 30) -> int:
    """Durata in slot, arrotondata per eccesso, almeno 1 slot."""
    return max(1, math.ceil(minutes / slot_minutes))
