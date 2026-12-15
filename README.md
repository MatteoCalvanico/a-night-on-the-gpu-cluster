# Una notte sul cluster GPU

Progetto 4 di Fondamenti di Intelligenza Artificiale: scheduling di job su un cluster GPU
come CSP (con [aima-python](https://github.com/aimacode/aima-python)) e rete neurale per
prevedere la durata dei job.

## Installazione

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

I test delle parti non ancora implementate risultano saltati (`skipped`), non falliti.

## Struttura

- `src/cluster/` modello della notte, CSP, generatore, metodi di ricerca (es. 1-4)
- `src/durations/` storico dei job, rete neurale, simulazione (es. 5)
- `src/plots/` grafici
- `experiments/` uno script per esercizio, risultati in `results/`
- `tests/` test, uno per esercizio
- `third_party/aima/` copia parziale di aima-python
- `report/` relazione LaTeX (template NeurIPS)

## Decisioni prese (15 dicembre)

| # | Decisione | Scelta | Perché |
| --- | --- | --- | --- |
| 1 | Formato dei dati (`cluster/model.py`) | Confermato: slot da 30 minuti (24 per notte), deadline come istante di fine, dipendenze come lista di id, valore di una variabile = `(nodo, slot di inizio)` | È la base del codice di entrambi: ogni modifica successiva costringerebbe tutti e due a rifare lavoro. |
| 2 | Durata e tipo di GPU | Ogni job dichiara il tipo di GPU che vuole (`Job.gpu_type`: 80 o 24) e può girare solo su quei nodi. È un vincolo unario, insieme a memoria e deadline | Nello storico la durata dipende dalla GPU, ma nel CSP il nodo si sceglie durante la ricerca. Così la durata di un job è un numero solo, noto prima di pianificare: la rete prevede un valore, il CSP resta con durate fisse e l'esperimento sul margine non è falsato. È anche realistico: sui cluster veri si chiede il tipo di GPU quando si lancia il job. |
| 3 | Codifica del tipo di GPU | Un numero, 80 o 24, ovunque: nei job, nei nodi, nello storico, nella rete | Una sola codifica evita conversioni e confusione tra le due parti. |
| 4 | Caratteristiche e durata vera dei job delle notti (es. 5) | B scrive `sample_features(rng)` e `true_minutes(features, rng)` in `durations/history.py`. Lo storico le usa, e il generatore di A le chiama con `generate_night(with_features=True)` | I job delle notti devono somigliare a quelli dello storico, altrimenti la rete prevede casi mai visti. Con un'unica formula, scritta da chi fa l'es. 5, le due parti non possono divergere. Nome, firma e chiavi delle due funzioni sono l'interfaccia: non si cambiano senza accordarsi. |
| 5 | Vicini nel grafo dei vincoli | Li decide A. I test chiedono solo che siano vicini i job che possono finire sullo stesso nodo (stesso tipo di GPU) e quelli legati da una dipendenza | È una scelta interna all'es. 1. Con la decisione 2 il grafo non è completo: job con GPU diverse non si incontrano mai, salvo dipendenze. |
| 6 | Most-constrained (es. 3) | Un vicino non ancora assegnato conta 1, una dipendenza conta 1 in più | Contare solo i vicini darebbe poca differenza tra i job dello stesso tipo di GPU; le dipendenze sono i vincoli più restrittivi. È anche un buon argomento per l'orale. |

### Da decidere più avanti

| Decisione | Chi | Quando |
| --- | --- | --- |
| Distribuzioni del generatore e parametri di difficoltà | A | es. 1, entro il 20 dicembre |
| Intervalli delle caratteristiche e formula della durata | B | es. 5, entro il 20 dicembre (servono al generatore) |
| Fino a quanti nodi spingere il generate and test | A | es. 2 |
| Cosa succede al job che sta girando sul nodo guasto | A, poi insieme | es. 4 |
| Quando un job "rompe il piano" nella simulazione | B, poi insieme | es. 5 |
| Seed, numero di notti e dimensioni degli esperimenti finali | insieme | incontro del 10 gennaio |
| Es. 6 in appendice o a parte | insieme | febbraio |

## Divisione del lavoro

A = Matteo, B = Gianmichele. Ognuno lavora su un branch per esercizio e lo porta in `main`
con una pull request, che l'altro legge prima del merge.

| Esercizio | Chi | Branch | File | Serve prima | Test da far passare |
| --- | --- | --- | --- | --- | --- |
| Es. 1 - CSP e generatore | A | `a/es1-csp` | `cluster/csp.py`, `cluster/generator.py`, `cluster/graph.py` | - | `test_es1_model.py` |
| Es. 2 - ricerca e propagazione | A | `a/es2-ricerca` | `search/generate_and_test.py`, `search/inference.py` | es. 1 | `test_es2_search.py` |
| Es. 3 - node consistency e AC-3 | B | `b/es3-consistenza` | `search/consistency.py` | es. 1 | `test_es3_*` (parte consistenza) |
| Es. 3 - euristiche | B | `b/es3-euristiche` | `search/ordering.py` | es. 1, forward checking | `test_es3_*` (parte euristiche) |
| Es. 4 - ottimizzazione e guasto | A | `a/es4-ottimizzazione` | `search/optimization.py` | es. 2 | `test_es4_optimization.py` |
| Es. 4 - diagramma di Gantt | B | `b/gantt` | `plots/gantt.py` | - | `test_plots.py` |
| Es. 5 - caratteristiche e formula | B | `b/es5-storico` | `durations/history.py` (`sample_features`, `true_minutes`) | - | `test_es5_durations.py` (interfaccia, storico) |
| Es. 5 - rete | B | `b/es5-rete` | `durations/network.py` | storico | `test_es5_durations.py` (rete) |
| Es. 5 - simulazione e margine | B | `b/es5-simulazione` | `durations/simulate.py` | es. 2 | `test_es5_durations.py` (simulazione) |
| Es. 6 - esercizi a mano | A + B | - | `report/` | - | `test_aima.py` per verificare |
| Relazione | A + B | `relazione` | `report/main.tex` | tutto | - |

L'es. 1 sblocca quasi tutto il resto: A lo porta in `main` per primo. Nel frattempo B lavora
sull'es. 5 e sul Gantt, che non ne dipendono, e consegna per prime le due funzioni condivise
con il generatore (decisione 4).

## Regole per lavorare in parallelo

- `main` deve sempre avere i test verdi o saltati, mai falliti: `python -m pytest` prima di ogni pull request.
- Non si cambiano le firme delle funzioni né il formato dei dati (`cluster/model.py`) senza
  accordarsi: se serve, si fa in una pull request a parte.
- I file in `third_party/aima/` non si modificano.
- Ogni esperimento salva in `results/` e annota 3-4 righe di osservazioni nella sezione
  corrispondente di `report/main.tex`: a febbraio la relazione si scrive da lì.
