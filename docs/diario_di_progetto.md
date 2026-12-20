# Diario di progetto

Ragionamenti, tentativi e misure dietro le scelte del progetto, esercizio per esercizio.
Serve per scrivere la relazione e per prepararsi all'orale: per ogni scelta dice cosa si è
deciso, perché, cosa si è scartato e quali misure la sostengono.

La tabella "Decisioni prese" del README resta il riepilogo condiviso: le scelte che toccano
entrambi vanno riportate anche lì, dopo averle concordate.

**Come aggiungere una voce.** Scriverla subito, quando la scelta è fresca, con questa forma:

- **Scelta**: cosa si è deciso, con i valori.
- **Perché**: il ragionamento.
- **Scartato**: le alternative provate o considerate, e perché non vanno.
- **Misure**: i numeri che sostengono la scelta.
- **Aperto**: cosa resta da decidere, e con chi.

---

## Es. 1 · Modello CSP, generatore e grafo (`src/cluster/csp.py`, `generator.py`, `graph.py`)

### 19 dicembre · Vincoli unari e binari in `src/cluster/csp.py` (Matteo)

- **Scelta**: implementati `NightCSP.unary_ok` e `binary_constraint` sul branch `a/es1-csp`:
  - `unary_ok(var, val)` incrementa subito `self.nchecks += 1` (prima di ogni `return`) e
    verifica: tipo di GPU (`job.gpu_type == node.gpu_mem_gb`), memoria sufficiente
    (`job.mem_gb <= node.gpu_mem_gb`) e fine entro la deadline
    (`start + job.duration <= job.deadline`).
  - `binary_constraint(night)` restituisce una closure simmetrica `constraint(A, a, B, b)`
    che verifica: (1) dipendenze in entrambe le direzioni (`B in job_a.depends_on` richiede
    `start_a >= end_b`, e simmetrico per `A in job_b.depends_on`); (2) non sovrapposizione
    sullo stesso nodo (`node_a == node_b` vieta `start_a < end_b and start_b < end_a`).
- **Perché**:
  - AIMA gestisce nativamente solo vincoli binari e conta `nchecks` solo dentro
    `CSP.constraints`: incrementare `self.nchecks` in testa a `unary_ok` rende confrontabili
    controlli unari e binari nelle misure degli es. 2 e 3.
  - Controllare sia `gpu_type` sia `mem_gb` (con `>` per l'errore, non `>=`) cattura i job
    impossibili che chiedono più di 80 GB senza bocciare quelli che usano esattamente tutta
    la memoria del nodo.
  - La closure cattura `night` rispettando la firma a 4 argomenti `(A, a, B, b)` di AIMA,
    e la doppia verifica sulle dipendenze garantisce `f(A, a, B, b) == f(B, b, A, a)`.
- **Scartato**:
  - *Confronto `job.mem_gb >= node.gpu_mem_gb` per il fallimento*: escluderebbe job validi da
    80 GB esatti su nodi da 80 GB (presenti anche nelle fixture di `tests/conftest.py`).
  - *Potare i vincoli unari già nei domini iniziali*: impedirebbe di misurare l'effetto della
    node consistency nell'es. 3.
- **Misure**: verificati insieme a `build_csp` nella voce successiva (tutti i 14 test sul CSP
  in `tests/test_es1_model.py` verdi).

### 19 dicembre · Costruzione del CSP e grafo dei vicini (`build_csp`, `_build_neighbors`) (Matteo)

- **Scelta**: completata `build_csp(night)` in `src/cluster/csp.py` con funzione di supporto
  privata `_build_neighbors(night)`:
  - `variables`: lista `[j.id for j in night.jobs]`.
  - `domains[j.id]`: tutte le tuple `(n.id, start)` per ogni nodo `n` in `night.nodes` e ogni
    `start` in `range(night.n_slots - j.duration + 1)` (senza filtrare i vincoli unari).
  - `neighbors` (Decisione 5 del README): due job diversi `a` e `b` sono vicini se e solo se
    hanno lo stesso `gpu_type` presente tra i nodi del cluster (`a.gpu_type in available_gpus`)
    **oppure** uno dipende dall'altro (`b.id in a.depends_on or a.id in b.depends_on`).
- **Perché**:
  - Estrarre `_build_neighbors` tiene leggibile `build_csp` senza alterare nessuna firma
    pubblica.
  - Non aggiungere archi tra job con `gpu_type` diverso e senza dipendenza sfrutta la
    Decisione 2: il grafo dei vincoli non è completo, ma formato da due componenti (80 GB e
    24 GB) collegate solo dagli archi di dipendenza, riducendo i controlli binari superflui
    nella ricerca e in AC-3.
  - Verificare entrambi i versi della dipendenza garantisce la simmetria richiesta da AIMA
    (`B in neighbors[A]` ⇔ `A in neighbors[B]`).
- **Scartato**:
  - *Grafo completo tra tutti i job*: aggiungerebbe archi inutili tra job che non possono mai
    finire sullo stesso nodo (GPU diverse e nessuna dipendenza), gonfiando `nchecks` in
    propagazione e AC-3.
- **Misure**:
  - `pytest tests/test_es1_model.py`: **14 passed, 8 skipped** (tutti i test sul CSP verdi;
    restano saltati solo gli 8 test del generatore).
  - Suite completa `pytest`: **43 passed, 52 skipped** (+19 test rispetto a `main`: oltre ai
    14 dell'es. 1, passano già anche i 5 test di backtracking AIMA in `tests/test_es2_search.py`
    su `tiny_night`, `busy_night` e le 3 notti impossibili).
- **Aperto**:
  - progettare distribuzioni, parametri di difficoltà e 3 notti impossibili in
    `src/cluster/generator.py` (con TODO per scartare/riestrarre job `> n_slots` quando
    `with_features=True`);
  - implementare `draw_constraint_graph` in `src/cluster/graph.py` e lo script
    `experiments/es1_modello.py`.

### 19 dicembre · Design del generatore delle notti (`src/cluster/generator.py`) (Matteo)

- **Scelta**: definite le distribuzioni, i parametri di difficoltà (con valori di default
  retrocompatibili) e la costruzione delle 3 notti impossibili per `generate_night`:
  - **Durate (`with_features=False`, es. 1–4)**: intero uniforme in `1..max_duration` con
    `max_duration = 4` (media 2,5 slot ≈ 75 min).
  - **GPU e memoria (`with_features=False`)**: `gpu_type` estratto tra i tipi presenti nei
    `nodes` (50/50 su `DEFAULT_NODES` e `SMALL_NODES`); `mem_gb <= gpu_type` coerente con il
    tipo (es. 32–80 GB su 80 GB, 8–24 GB su 24 GB).
  - **Modalità `with_features=True` (es. 5)**: usa `sample_features`, `true_minutes` e
    `minutes_to_slots` di `src/durations/history.py`, **scartando e riestraendo** eventuali
    job con `true_duration > n_slots` (chiude il TODO del 17 dicembre). `mem_gb` stimata con
    la regola di Adam (∼16 byte/parametro → `ceil(params_m * 16 / 1000)`, clamped in
    `[1, gpu_type]`).
  - **Dipendenze (DAG)**: per ogni job `i > 0`, con probabilità `dep_prob = 0.25` (≤ 30%),
    dipende da un job precedente `p < i` la cui fine minima lasci spazio alla catena entro
    `n_slots`.
  - **Deadline miste**: metà dei job (`tight_deadline_prob = 0.5`) con deadline anticipata
    prima di fine notte (ma sempre `>= min_end[i]` della propria catena di dipendenze),
    l'altra metà con `deadline = n_slots` (08:00).
  - **Notti impossibili (`impossible`)**: costruite modificando gli **ultimi** 1–3 job (così
    nessun altro job dipende da loro):
    - `"memoria"`: ultimo job con `mem_gb = max_gpu + 16` (96 GB) → scoperto da node
      consistency;
    - `"deadline"`: ultimi 2 job `a → b` con `d_a = 4`, `d_b = 3`, `deadline_b = 6`
      (`b` valido da solo, impossibile in coppia) → scoperto da AC-3;
    - `"capacita"`: su `k` nodi dello stesso tipo GPU: se `k >= 2`, ultimi `k + 1` job da
      4 slot con `deadline = 4`; se `k == 1` (come `SMALL_NODES`), ultimi 3 job da 2 slot
      con `deadline = 4` → ogni coppia si incastra (AC-3 dice ok), ma il gruppo no →
      scoperto solo dalla ricerca.
- **Perché**:
  - Con `1..4` slot (media 2,5), 30 job occupano in media ∼75 / 96 slot-nodo (∼78%): abbastanza
    pieni da rendere la ricerca interessante, ma lasciando margine per deadline e dipendenze;
    su `small_night` (8 job, 48 slot-nodo) sono ∼20 / 48 slot (∼42%).
  - Vincolare le dipendenze a `p < i` garantisce un DAG senza cicli per costruzione, e tenere
    `dep_prob = 0.25` dà ∼6–7 dipendenze su 30 job e ∼1–2 su `small_night` (visibili nel grafo
    senza creare catene rigide).
  - Imporre `deadline >= min_end[i]` evita di creare per sbaglio notti impossibili di tipo
    `"deadline"` quando `impossible=None`.
  - Il ramo `k == 1` in `"capacita"` (3 job da 2 slot entro 4 su 1 nodo) è necessario perché
    su `SMALL_NODES` (1 nodo 80 GB, 1 nodo 24 GB) mettere 2 job da 4 slot entro 4 verrebbe
    scoperto già da AC-3 (sarebbe una coppia incompatibile), mentre 3 job da 2 slot in `[0, 4)`
    restano *arc-consistent* (ogni coppia si sistema su `[0, 2)` e `[2, 4)`).
- **Scartato**:
  - *Durate `1..5` slot*: media 3,0 → 90 / 96 slot (∼94%), troppo vicino alla saturazione
    fisica del cluster su 30 job.
  - *Deadline tutte uguali a `n_slots`*: troppo facile e poco realistico rispetto alla traccia.
  - *Modificare i primi job per le notti impossibili*: rischierebbe di rompere le dipendenze
    dei job successivi.
- **Misure** (20 dicembre, implementazione completata in `src/cluster/generator.py`):
  - `pytest tests/test_es1_model.py`: **22 passed, 0 skipped** (incluso
    `test_nights_for_the_neural_network`). Suite completa: **51 passed, 44 skipped**.
  - **Verifica dei 3 livelli di impossibilità** (sia su `DEFAULT_NODES` 30 job / 4 nodi,
    sia su `SMALL_NODES` 8 job / 2 nodi, con node consistency + AC-3 AIMA + `forward_checking` + `mrv`):
    - `"memoria"`: scoperta da node consistency (0 nodi visitati);
    - `"deadline"`: supera node consistency, scoperta da AC-3 (0 nodi visitati);
    - `"capacita"`: supera sia node consistency sia AC-3, scoperta dalla ricerca (4 nodi visitati).
  - **Statistiche su 200 seed** (`seed = 0..199`):
    - `small_night` (8 job, 2 nodi): media **20,4 / 48 slot**, **1,8** dipendenze, 0/200
      sovraccarichi per GPU; 20/20 risolvibili sui primi 20 seed;
    - `generate_night()` (30 job, 4 nodi): media **75,5 / 96 slot**, **7,5** dipendenze;
      39/200 notti (19,5%) sforano per varianza statistica i 48 slot su almeno un tipo di GPU
      (15/200 su 80 GB, 24/200 su 24 GB);
    - `generate_night(with_features=True)` (30 job, 4 nodi): media **63,8 / 96 slot**,
      **7,0** dipendenze; 34/200 (17%) sforano su almeno un tipo di GPU (9/200 su 80 GB,
      25/200 su 24 GB — coerente con il maggior carico in slot della 24 GB notato il 17 dic).
- **Aperto**:
  - valutare insieme (incontro del 10 gennaio) se per gli esperimenti finali su 30 job
    tenere l'estrazione indipendente dei `gpu_type` o scegliere seed garantiti risolvibili /
    bilanciare il numero di job per tipo di GPU.

### 20 dicembre · Grafo dei vincoli e script esperimento (`src/cluster/graph.py`, `experiments/es1_modello.py`) (Matteo)

- **Scelta**:
  - Implementata `draw_constraint_graph(csp, path)` in puro `matplotlib` (senza aggiungere
    dipendenze come `networkx`): nodi disposti su un cerchio **raggruppati per `gpu_type`**
    (80 GB in blu sul semicerchio sinistro, 24 GB in arancione sul semicerchio destro, con
    etichetta `J<id>` e `d=<slot>`).
  - Archi distinti visivamente: linea grigia per la non sovrapposizione sulla stessa GPU;
    freccia rossa orientata padre → figlio per le dipendenze (dritta tra GPU diverse,
    leggermente curva quando coesiste con la linea grigia sulla stessa GPU).
  - In `experiments/es1_modello.py` usato `small_night(seed=5)` per generare
    `results/grafo_vincoli.pdf`.
- **Perché**:
  - Raggruppare i nodi per `gpu_type` rende immediatamente leggibile nella relazione la
    struttura a due componenti indotta dalla Decisione 2 (invece di un groviglio di archi
    su nodi mescolati).
  - `seed=5` bilancia esattamente i due gruppi (4 job 80 GB, 4 job 24 GB) e mostra entrambi
    i casi di dipendenza: intra-GPU (`J0 → J1`, su 24 GB) e cross-GPU (`J0 → J2`, ponte tra
    24 GB e 80 GB). Con `seed=0` invece uscivano per caso 0 dipendenze.
- **Scartato**:
  - *Cerchio ordinato per ID `0..7`*: mescola i job 80 GB e 24 GB e nasconde la separazione
    in due sottografi.
  - *`small_night(seed=0)` per la figura*: 0 archi di dipendenza, non mostrerebbe il ponte
    tra i due sottografi.
- **Misure** (`experiments/es1_modello.py`, `seed=5`): 8 variabili, dominio medio iniziale
  **43,8** valori, **13** archi totali (12 di non sovrapposizione = due clique K₄ da 6
  archi ciascuna, più 1 arco ponte `J0 → J2`, e 1 dipendenza sovrapposta `J0 → J1`, per un
  totale di **2** dipendenze). Figura verificata visivamente in `results/grafo_vincoli.pdf`.
- **Aperto**:
  - confermare il seed definitivo della notte piccola nell'incontro del 10 gennaio e copiare
    la figura in `report/figures/` quando si compila `report/main.tex`;
  - aggiungere 3–4 righe di osservazioni nella sezione Es. 1 di `report/main.tex`.

---

## Es. 5 · Storico dei job (`src/durations/history.py`)

Lo storico è sintetico: lo generiamo noi. `sample_features` estrae le caratteristiche di un
job e `true_minutes` ne calcola la durata vera. Le stesse due funzioni servono anche al
generatore delle notti di Matteo (`generate_night(with_features=True)`, decisione 4 del
README), quindi i job dello storico e quelli delle notti sono uguali. Ogni scelta segue due
criteri: **realismo** e **compatibilità con la notte**.

### 16 dicembre · Distribuzioni log-uniformi per `params_m` e `dataset_gb` (Gianmichele)

- **Scelta**: `params_m` e `dataset_gb` si estraggono in modo log-uniforme: si sceglie a caso
  l'esponente tra `log10(min)` e `log10(max)` e si calcola `10 ** esponente`. `epochs` è un
  intero uniforme.
- **Perché**: i due intervalli coprono più ordini di grandezza. Con la log-uniforme ogni ordine
  di grandezza (10–100, 100–1.000, …) ha circa la stessa probabilità, come sui cluster veri,
  dove i modelli piccoli sono i più comuni. Le epoche invece coprono un solo ordine di
  grandezza, quindi basta l'uniforme.
- **Scartato**: l'uniforme tra 10 e 5.000. Il 70% dei modelli sarebbe stato sopra 1.500
  milioni, quindi obbligato sui soli 2 nodi da 80 GB: notti quasi sempre impossibili e poco
  realistiche.
- **Misure** (10.000 estrazioni, intervalli iniziali): con la log-uniforme i modelli sopra
  1.500 milioni scendono dal 69,5% al 18,4%, e metà dei dataset sta sotto 0,1 GB.

### 16 dicembre · Tipo di GPU legato a `params_m` (Gianmichele)

- **Scelta**: prima si estrae `params_m`, poi `gpu_type`. Sopra 1.500 milioni di parametri
  sempre 80, altrimenti 80 o 24 a caso, con probabilità 50%.
- **Perché**:
  - *Memoria*: addestrare con Adam costa circa 16 byte per parametro (pesi, gradienti e due
    momenti). 24 GB ÷ 16 byte ≈ 1.500 milioni di parametri, 80 GB ÷ 16 byte ≈ 5.000 milioni.
    I parametri devono stare tutti nella GPU, mentre il dataset arriva un batch alla volta:
    per questo la regola guarda `params_m` e non `dataset_gb`.
  - *50/50 per i modelli piccoli*: se andassero sempre sulla 24 GB, nello storico `params_m`
    e `gpu_type` sarebbero sempre legati, e la rete non potrebbe separare i due effetti sulla
    durata. Mischiando, vede lo stesso tipo di modello su entrambe le GPU.
- **Scartato**: modelli piccoli sempre sulla 24 GB (il motivo è sopra), e sempre sulla 80 GB
  (che lascerebbe vuoti i nodi da 24 GB).
- **Misure**: con gli intervalli finali il 54% dei job va sulla 80 GB.
- **Aperto**: i nodi sono 2 da 80 GB e 2 da 24 GB, quindi i nodi grandi sono un po' più
  carichi. Per avere metà e metà in totale, la probabilità per i modelli piccoli andrebbe
  abbassata: da decidere con Matteo.

### 16 dicembre · Formula della durata: 6·N·T (Gianmichele)

- **Scelta**: `true_minutes` calcola, in quattro passi:
  1. token letti = `dataset_gb` × 10⁹ byte ÷ 4 byte per token × `epochs`;
  2. operazioni = 6 × parametri × token letti;
  3. secondi = operazioni ÷ velocità della GPU (`GPU_FLOPS`: 10¹⁴ FLOP/s per la 80 GB,
     3·10¹³ per la 24 GB);
  4. minuti = secondi ÷ 60, moltiplicati per il rumore (voce successiva).
- **Perché**: 6·N·T è la regola empirica delle *scaling laws* (Kaplan et al., 2020): per ogni
  token ogni parametro serve in circa 2 operazioni nel passo in avanti e circa 4 nel calcolo
  dei gradienti. La durata è quindi proporzionale al **prodotto** delle feature: raddoppiando
  parametri, dataset o epoche, la durata raddoppia. Le velocità sono ordini di grandezza
  scelti per la simulazione: la GPU piccola è circa 3 volte più lenta, ed è per questo che
  `gpu_type` è una feature.
- **Scartato**: usare la memoria della GPU come velocità (`gpu_type * 10**9`). Il rapporto
  80/24 era simile, ma memoria e velocità sono grandezze diverse e il 10⁹ non era
  giustificabile.
- **Misure**: controllo a mano con SmolLM2-360M, 0,1 GB e 3 epoche: 27 minuti sulla 80 GB e
  90 sulla 24 GB. Il codice dà esattamente questi valori.
- **Errore da ricordare**: nella prima versione c'erano due errori di scala che quasi si
  annullavano (10⁶ invece di 10⁹ byte per GB, e la velocità sbagliata). Il risultato "sembrava
  giusto": 33,8 minuti invece di 27. Solo il confronto con il calcolo a mano l'ha scoperto.

### 16 dicembre · Rumore lognormale (Gianmichele)

- **Scelta**: la durata si moltiplica per `rng.lognormal(0, 0.2)`.
- **Perché**: job con le stesse caratteristiche nella realtà non durano uguale (rete, disco,
  valutazioni intermedie). Il fattore vale circa 1, quasi sempre tra 0,7 e 1,5, e non è mai
  negativo. È moltiplicativo perché un imprevisto pesa di più su un job lungo. È la parte che
  nessuna rete può prevedere: per questo nella simulazione dell'es. 5 servirà un margine.
- **Scartato**: un rumore additivo, che potrebbe rendere negative le durate brevi e
  trascurabile l'incertezza su quelle lunghe.

### 16 dicembre · Taratura degli intervalli (Gianmichele)

- **Scelta**: `params_m` 10–2.500, `dataset_gb` 0,02–0,2, `epochs` 1–5.
- **Perché**: una notte ha 4 nodi × 24 slot = 96 slot-nodo per 30 job, quindi in media al
  massimo circa 3 slot per job, e nessun job può superare le 12 ore. Ma i job non devono
  neanche essere troppo corti: con quasi tutti i job da un solo slot il CSP diventa banale, e
  nell'es. 5 un errore della rete non cambierebbe mai il numero di slot. Obiettivo: una media
  di circa 2–3 slot. I limiti sono rimasti realistici: `PARAMS_MAX` sopra 1.500, così resta la
  regola sulla GPU da 80 GB; epoche fino a 5 (il default di Hugging Face è 3); dataset da 5 a
  50 milioni di token, una dimensione da fine-tuning.
- **Tentativi** (10.000 job estratti per ogni versione):

  | Versione | params_m | dataset_gb | epochs | Media in slot | Oltre 12 ore | Esito |
  | --- | --- | --- | --- | --- | --- | --- |
  | 1 · iniziale | 10–5.000 | 0,01–1 | 1–10 | 6,2 | 11,8% | troppo lunghi: caso peggiore 208 ore |
  | 2 · tagli forti | 10–2.500 | 0,01–0,1 | 1–5 | 1,5 | 0% | troppo corti: 80% dei job in 1 slot |
  | 3 · solo il massimo | 10–2.500 | 0,01–0,5 | 1–5 | 3,0 | 1,5% | torna la coda |
  | 4 · **finale** | 10–2.500 | 0,02–0,2 | 1–5 | 2,2 | 0,13% | scelta |

- **Cosa si è imparato**:
  - le feature si moltiplicano, quindi tre dimezzamenti fanno ÷ 8, non ÷ 6;
  - i limiti valgono per tutti i job: tagliare il caso peggiore di 40 volte ha ridotto la
    media di circa 15;
  - con la log-uniforme, alzare solo il massimo allarga l'intervallo e allunga soprattutto i
    job già grandi (versione 3). Raddoppiare entrambi gli estremi raddoppia invece ogni durata
    (versione 4);
  - una percentuale piccola per job diventa grande per notte: con l'1,5% di job oltre le
    12 ore, 1 − 0,985³⁰ ≈ 37% delle notti avrebbe almeno un job che non entra.
- **Misure** (versione finale): mediana 12 minuti, media 2,16 slot (30 job ≈ 65 dei 96
  slot-nodo), 68% dei job in un solo slot, 1,6% oltre le 6 ore, 0,13% oltre le 12 ore,
  3,8% delle notti con almeno un job oltre le 12 ore.
- **Aperto**:
  - i job oltre le 12 ore non dipendono solo dal rumore. Senza rumore il caso peggiore sulla
    80 GB dura circa 10 ore, ma sulla 24 GB (1.500 milioni di parametri, 0,2 GB, 5 epoche)
    circa 21 ore. Dei 13 job oltre le 12 ore su 10.000, 12 sono sulla 24 GB. Si può lasciare
    così (il generatore scarta o riestrae i job che non entrano), oppure ridurre il caso
    peggiore sulla GPU piccola;
  - gli intervalli sono l'interfaccia con il generatore di Matteo: vanno confermati con lui
    **entro il 20 dicembre**, insieme alla media in slot che gli serve per le notti.

### 17 dicembre · Conferma interfaccia dello storico e punti aperti PR #1 (Matteo)

Dopo il merge della PR #1 (`49df96d`) e un breve commit di pulizia su `src/durations/history.py`
(`77bb3f2`: docstring di `epochs` allineata a 1–5, costanti `EPOCHS_MIN`/`EPOCHS_MAX` e
`MAX_PARAMS_24GB`, cast a `int`/`float` nativi Python), abbiamo chiuso i tre punti aperti
della PR #1:

- **Scelta**:
  - **Intervalli e durata media (punto A)**: confermati (`params_m` 10–2.500, `dataset_gb`
    0,02–0,2, `epochs` 1–5) per `with_features=True` (es. 5). Per gli es. 1–4 il generatore
    base userà durate scelte indipendentemente da Matteo.
  - **Job oltre le 12 ore (punto B)**: `history.py` resta invariato; i rarissimi job con
    `true_duration > n_slots` verranno **scartati e riestratti** in
    `generate_night(with_features=True)` (scelta 1).
  - **Bilanciamento GPU 50/50 sui modelli ≤ 1.500M (punto C)**: **non** abbassare la
    probabilità verso la 80 GB; mantenere per ora lo split 50/50.
- **Perché**:
  - *Durate*: un'occupazione media intorno al 68–70% lascia margine sufficiente per
    deadline, dipendenze e maggiorazioni dell'es. 5.
  - *Job > 12 ore*: se entrassero in `build_csp`, avrebbero dominio vuoto rendendo la notte
    impossibile per caso. Riestrarli nel generatore risolve il problema senza dover ritarare
    lo storico di Gianmichele, con un bias trascurabile (∼0,13–0,21%).
  - *Bilanciamento GPU*: guardare solo il numero di job (54% su 80 GB vs 46% su 24 GB)
    inganna, perché la 24 GB è circa 3,3 volte più lenta. In termini di **slot occupati**,
    i nodi da 24 GB sono già più carichi di quelli da 80 GB: abbassare la quota di 80 GB
    peggiorerebbe lo sbilanciamento. Tenere il 50/50 preserva intanto un dataset bilanciato
    sui modelli piccoli, così la rete distingue bene l'effetto di `gpu_type`.
- **Scartato**:
  - *Ritarare `history.py` per eliminare i job > 12 ore*: più invasivo per una frazione
    minima dei casi.
  - *Abbassare la probabilità di 80 GB per portare il conteggio dei job a 50/50*: sposterebbe
    altro carico sulle 24 GB già più piene.
- **Misure** (`generate_history(10000, seed=0)`, con arrotondamento a slot da 30 min):
  - **Totale**: media 2,25 slot/job (∼67,6 / 96 slot per 30 job, ∼70%).
  - **24 GB**: 45,6% dei job, media 63,0 min (2,74 slot), ∼37,4 / 48 slot su 30 job (∼78%),
    21 job > 12 ore (0,21%).
  - **80 GB**: 54,4% dei job, media 34,2 min (1,85 slot), ∼30,1 / 48 slot su 30 job (∼63%),
    0 job > 12 ore.
- **Aperto / TODO**:
  - [x] **TODO (Matteo, es. 1)**: in `generate_night(with_features=True)`
    (`src/cluster/generator.py`), scartare e riestrarre i job con `true_duration > n_slots`
    *(fatto il 20 dicembre)*.
  - [ ] **Conferma (con Gianmichele)**: verificare i numeri su slot per GPU e confermare di
    tenere il 50/50; se nell'es. 5, aggiungendo il margine alle previsioni, i nodi da 24 GB
    si saturassero troppo presto, valutare di **alzare** (non abbassare) la quota verso 80 GB
    per i modelli ≤ 1.500M.

