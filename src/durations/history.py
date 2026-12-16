"""Es. 5 - Storico dei job passati."""

from __future__ import annotations

import math

# Una riga per job passato. gpu_type è un numero (80 o 24), come Job.gpu_type.
COLUMNS = ["params_m", "dataset_gb", "epochs", "gpu_type", "duration_min"]
FEATURES = ["params_m", "dataset_gb", "epochs", "gpu_type"]
TARGET = "duration_min"
GPU_TYPES = (80, 24)
GPU_FLOPS = {80: 1e14, 24: 3e13}
BYTES_PER_GB = 1e9
BYTES_PER_TOKEN = 4
PARAMS_MIN, PARAMS_MAX, DATASET_MIN, DATASET_MAX = 10, 5000, 0.01, 1


def sample_features(rng) -> dict:
    """Caratteristiche di un job: dict con le chiavi FEATURES.

    params_m:
        Numero di parametri del modello in milioni.
        Si è deciso di calcolare i valori in scala logaritmica e poi riportarli alla scala originale,
        questo perchè in questo modo ogni ordine di grandezza ha la stessa probabilità di essere campionato,
        invece che valori lineari che favorirebbero gli ordini di grandezza più grandi.

    dataset_gb:
        Dimensione del dataset in gigabyte.
        Anche in questo caso si campiona in scala logaritmica per dare uguale probabilità a ogni ordine di grandezza.
        Questo permette di avere sia dataset molto piccoli che molto grandi con probabilità simile.
    
    epochs:
        Numero di epoche di addestramento.
        Viene campionato uniformemente tra 1 e 10 per avere una varietà di durate dei job senza eccedere i limiti di una notte di 12 ore.
    
    gpu_type:
        Tipo di GPU utilizzata per il job.
        Se il modello ha più di 1500 milioni di parametri si usa la GPU 80, altrimenti si sceglie casualmente tra 80 e 24.
        Se i modelli piccoli andassero sempre sulla 24 GB nello storico params_m e gpu_type sarebbero fortemente correlati, rendendo difficile per la rete imparare l'effetto della GPU sulla durata.

    """
    esponente = rng.uniform(math.log10(PARAMS_MIN), math.log10(PARAMS_MAX))
    params_m = 10 ** esponente
    esponente = rng.uniform(math.log10(DATASET_MIN), math.log10(DATASET_MAX))
    dataset_gb = 10 ** esponente
    epochs = rng.integers(1, 11)

    if params_m > 1500:
        gpu_type = 80
    else:
        gpu_type = 80 if rng.random() < 0.5 else 24
        
    
    return {
        "params_m": params_m,
        "dataset_gb": dataset_gb,
        "epochs": epochs,
        "gpu_type": gpu_type,
    }


def true_minutes(features: dict, rng) -> float:
    """Durata reale in minuti: la formula (con rumore) che la rete dovrà imparare.

    Va descritta nella relazione. Interfaccia condivisa come sample_features.
    """
    tokens = features["dataset_gb"]*(BYTES_PER_GB/BYTES_PER_TOKEN)*features["epochs"]
    operations = 6 * features["params_m"] * 1000000 * tokens
    seconds = operations / GPU_FLOPS[features["gpu_type"]]

    fattore_rumore = rng.lognormal(0, 0.2)
    duration_in_minutes = seconds / 60 * fattore_rumore

    return duration_in_minutes


def generate_history(n: int = 2000, seed: int = 0):
    """DataFrame pandas con n job passati e le colonne COLUMNS.

    Ogni riga: features = sample_features(rng), duration_min = true_minutes(features, rng).
    """
    raise NotImplementedError("es. 5: storico dei job")


def minutes_to_slots(minutes: float, slot_minutes: int = 30) -> int:
    """Durata in slot, arrotondata per eccesso, almeno 1 slot."""
    return max(1, math.ceil(minutes / slot_minutes))
