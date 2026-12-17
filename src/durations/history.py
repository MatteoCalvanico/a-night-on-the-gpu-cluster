"""Es. 5 - Storico dei job passati."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

# Una riga per job passato. gpu_type è un numero (80 o 24), come Job.gpu_type.
COLUMNS = ["params_m", "dataset_gb", "epochs", "gpu_type", "duration_min"]
FEATURES = ["params_m", "dataset_gb", "epochs", "gpu_type"]
TARGET = "duration_min"
GPU_TYPES = (80, 24)
GPU_FLOPS = {80: 1e14, 24: 3e13}
BYTES_PER_GB = 1e9
BYTES_PER_TOKEN = 4
PARAMS_MIN, PARAMS_MAX, DATASET_MIN, DATASET_MAX = 10, 2500, 0.02, 0.2
EPOCHS_MIN, EPOCHS_MAX = 1, 5
MAX_PARAMS_24GB = 1500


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
        Viene campionato uniformemente tra 1 e 5 per avere una varietà di durate dei job senza eccedere i limiti di una notte di 12 ore.
    
    gpu_type:
        Tipo di GPU utilizzata per il job.
        Se il modello ha più di 1500 milioni di parametri si usa la GPU 80, altrimenti si sceglie casualmente tra 80 e 24.
        Se i modelli piccoli andassero sempre sulla 24 GB nello storico params_m e gpu_type sarebbero fortemente correlati, rendendo difficile per la rete imparare l'effetto della GPU sulla durata.

    """
    esponente = rng.uniform(math.log10(PARAMS_MIN), math.log10(PARAMS_MAX))
    params_m = 10 ** esponente
    esponente = rng.uniform(math.log10(DATASET_MIN), math.log10(DATASET_MAX))
    dataset_gb = 10 ** esponente
    epochs = int(rng.integers(EPOCHS_MIN, EPOCHS_MAX + 1))

    if params_m > MAX_PARAMS_24GB:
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

    tokens:
        Numero di token letti durante l'addestramento: dataset_gb * BYTES_PER_GB / BYTES_PER_TOKEN * epochs.
        Un GB sono 1e9 byte e un token di testo occupa in media circa 4 byte (BYTES_PER_TOKEN).
        Le epoche moltiplicano i token perché a ogni epoca il modello rilegge l'intero dataset.

    operations:
        Operazioni (FLOP) necessarie per l'addestramento, con la regola empirica 6 * N * T
        delle scaling laws (Kaplan et al., 2020): N parametri, T token letti.
        Per ogni token ogni parametro serve in circa 2 operazioni nel passo in avanti
        e circa 4 nel calcolo dei gradienti, da cui il 6.
        params_m è in milioni, quindi va moltiplicato per 1e6.
        La durata è quindi proporzionale al prodotto delle feature: raddoppiando
        parametri, dataset o epoche la durata raddoppia.

    seconds:
        Operazioni divise per la velocità effettiva della GPU (GPU_FLOPS).
        Sono ordini di grandezza scelti per la simulazione: 1e14 FLOP/s per la 80 GB
        e 3e13 per la 24 GB, che quindi è circa 3 volte più lenta. È per questo che
        gpu_type è una feature: lo stesso job dura circa 3 volte di più sulla GPU piccola.
        Controllo: SmolLM2-360M con 0,1 GB e 3 epoche dura 27 minuti sulla 80 GB e 90 sulla 24 GB.

    fattore_rumore:
        Fattore casuale lognormale con media logaritmica 0 e sigma 0.2: vale circa 1,
        quasi sempre tra 0,7 e 1,5, e non è mai negativo.
        Simula ciò che nella realtà fa variare la durata di job uguali (rete, disco, valutazioni intermedie).
        È moltiplicativo perché un ritardo cresce con la lunghezza del job.
        È la parte che nessuna rete può prevedere: per questo nell'es. 5 serve un margine sulle previsioni.

    Con gli intervalli di sample_features la durata media è di circa 2 slot da 30 minuti,
    così 30 job occupano in media circa 65 dei 96 slot-nodo di una notte. Solo lo 0,13% dei job
    supera le 12 ore. Senza rumore il caso peggiore sulla 80 GB dura circa 10 ore, ma sulla 24 GB
    (modello da 1.500 milioni, 0,2 GB, 5 epoche) circa 21 ore: quasi tutti i job oltre le 12 ore
    sono modelli vicini a 1.500 milioni sulla GPU piccola.
    """
    tokens = features["dataset_gb"]*(BYTES_PER_GB/BYTES_PER_TOKEN)*features["epochs"]
    operations = 6 * features["params_m"] * 1000000 * tokens
    seconds = operations / GPU_FLOPS[features["gpu_type"]]

    fattore_rumore = rng.lognormal(0, 0.2)
    duration_in_minutes = seconds / 60 * fattore_rumore

    return float(duration_in_minutes)


def generate_history(n: int = 2000, seed: int = 0):
    """DataFrame pandas con n job passati e le colonne COLUMNS.

    Ogni riga: features = sample_features(rng), duration_min = true_minutes(features, rng).
    """
    rng = np.random.default_rng(seed)
    rows = []

    for _ in range(n):
        features = sample_features(rng)
        duration_min = true_minutes(features, rng)
        rows.append({**features, TARGET: duration_min})

    return pd.DataFrame(rows, columns=COLUMNS)


def minutes_to_slots(minutes: float, slot_minutes: int = 30) -> int:
    """Durata in slot, arrotondata per eccesso, almeno 1 slot."""
    return max(1, math.ceil(minutes / slot_minutes))
