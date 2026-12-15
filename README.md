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
- `experiments/` uno script per ciascuno degli es. 1–5, risultati in `results/` e storico in `data/`
- `tests/` test degli es. 1–5, del checker, dei grafici e di AIMA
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
| Intervalli delle caratteristiche e formula della durata | B | es. 5, entro il 20 dicembre (servono a `generate_night(with_features=True)`) |
| Fino a quanti nodi spingere il generate and test | A | es. 2 |
| Cosa succede al job che sta girando sul nodo guasto | A, poi insieme | es. 4 |
| Quando un job "rompe il piano" nella simulazione | B, poi insieme | es. 5 |
| Seed, numero di notti e dimensioni degli esperimenti finali | insieme | incontro del 10 gennaio |
| Es. 6 in appendice o a parte | insieme | febbraio |

## Divisione del lavoro

**A = Matteo, B = Gianmichele.** Per il codice si usano i branch indicati in tabella.
Chi non ha scritto il codice legge la pull request prima del merge in `main`.

I percorsi Python sono relativi a `src/`, i test a `tests/`. Il modello dei dati, il checker
e `cluster/search/runner.py` sono già disponibili. Per eseguire `run()` serve anche
`build_csp()` dell'es. 1.

| Attività | Chi | Branch | File | Prerequisiti per lo sviluppo e i test di base | Test |
| --- | --- | --- | --- | --- | --- |
| 1 · CSP, generatore e grafo | A | `a/es1-csp` | `cluster/csp.py`, `cluster/generator.py`, `cluster/graph.py` | Si parte subito. Per il grafo servono la notte piccola e il CSP | `test_es1_model.py` |
| 2 · Ricerca e propagazione | A | `a/es2-ricerca` | `cluster/search/generate_and_test.py`, `cluster/search/inference.py` | CSP dell'es. 1. I test usano notti costruite a mano | `test_es2_search.py` |
| 3 · Node consistency e AC-3 | B | `b/es3-consistenza` | `cluster/search/consistency.py` | CSP dell'es. 1. Nei test si applica prima la node consistency, poi AC-3 | `test_es3_ordering_consistency.py` (consistenza) |
| 3 · Euristiche | B | `b/es3-euristiche` | `cluster/search/ordering.py` | CSP dell'es. 1. Si può procedere in parallelo alla consistenza | `test_es3_ordering_consistency.py` (euristiche) |
| 4 · Ottimizzazione e guasto | A | `a/es4-ottimizzazione` | `cluster/search/optimization.py` | CSP dell'es. 1 e backtracking di AIMA. Per ripianificare serve un piano iniziale | `test_es4_optimization.py` |
| 4 · Diagramma di Gantt | B | `b/gantt` | `plots/gantt.py` | Si parte subito con un piano costruito a mano | `test_plots.py` |
| 5 · Caratteristiche, formula e storico | B | `b/es5-storico` | `durations/history.py` | Si parte subito con `sample_features` e `true_minutes`, poi si implementa `generate_history` | `test_es5_durations.py` (interfaccia e storico) |
| 5 · Rete | B | `b/es5-rete` | `durations/network.py` | Per provare l'architettura bastano PyTorch e `FEATURES`. Per addestrarla serve lo storico | `test_es5_durations.py` (forma dell'output) |
| 5 · Simulazione e margine | B | `b/es5-simulazione` | `durations/simulate.py` | Si parte subito con previsioni e piano di esempio | `test_es5_durations.py` (simulazione) |
| 6 · Esercizi a mano | A + B | — | `report/` o consegna separata | Si parte subito dalla traccia | `test_aima.py` come esempio da adattare |
| Relazione | A + B | `relazione` | `report/main.tex` | Ogni sezione si scrive durante l'esercizio. Per le conclusioni servono i risultati finali | Compilazione e controllo delle figure |

### Propedeuticità degli esperimenti

**Prima consegna in parallelo.** Matteo prepara il CSP e il generatore base, Gianmichele
le due funzioni condivise della decisione 4. Appena il CSP è pronto possono iniziare
gli es. 2 e 3, anche se il grafo e il generatore con caratteristiche sono ancora in corso.

| Esercizio e script in `experiments/` | Cosa serve per completarlo |
| --- | --- |
| 1 · `es1_modello.py` | A genera la notte piccola, costruisce il CSP e disegna il grafo. Solo la modalità `with_features=True` richiede le due funzioni di B. Quando sono disponibili, verificare che `test_nights_for_the_neural_network` passi senza essere saltato. |
| 2 · `es2_ricerca.py` | A confronta generate and test, backtracking, forward checking e i due look ahead sulla stessa notte piccola dell'es. 1. Conviene consegnare prima il forward checking per sbloccare i test di integrazione dell'es. 3. |
| 3 · `es3_euristiche.py` | Per finire i test di entrambe le parti serve il forward checking dell'es. 2. Per la tabella e i grafici B usa i metodi di ricerca da confrontare, le euristiche e il generatore dell'es. 1, incluse le notti impossibili per valutare la consistenza. |
| 4 · `es4_ottimizzazione.py` | A calcola il piano ottimo su una notte dell'es. 1 e ripianifica dopo il guasto delle 02:00. Per il confronto prima/dopo serve il Gantt di B. |
| 5 · `es5_durate.py` | B addestra e valuta la rete sullo storico. Per studiare il margine usa `generate_night(with_features=True)` dell'es. 1 e la rete addestrata. Per ogni margine risolve il CSP con le durate previste maggiorate e verifica il piano con le durate vere. |
| 6 · A mano | Indipendente dagli es. 1–5. A e B verificano i passaggi tra loro. Per il confronto con AIMA occorre usare i dati della traccia, in particolare i confini della mappa. |

Per gli **es. 4 e 5** si può iniziare con il backtracking di AIMA tramite `run()`.
Su notti più grandi si possono aggiungere la propagazione dell'es. 2 e le euristiche
dell'es. 3 se i tempi di ricerca lo richiedono.

## Regole per lavorare in parallelo

- `main` deve sempre avere i test verdi o saltati, mai falliti: `python -m pytest` prima di ogni pull request.
- Non si cambiano le firme delle funzioni né il formato dei dati (`cluster/model.py`) senza
  accordarsi: se serve, si fa in una pull request a parte.
- I file in `third_party/aima/` non si modificano.
- Chi cura lo script salva i risultati in `results/` e annota 3-4 righe di osservazioni
  nella sezione corrispondente di `report/main.tex`. A febbraio si completa insieme la relazione.
