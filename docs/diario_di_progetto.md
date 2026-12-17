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
  - [ ] **TODO (Matteo, es. 1)**: in `generate_night(with_features=True)`
    (`src/cluster/generator.py`), scartare e riestrarre i job con `true_duration > n_slots`.
  - [ ] **Conferma (con Gianmichele)**: verificare i numeri su slot per GPU e confermare di
    tenere il 50/50; se nell'es. 5, aggiungendo il margine alle previsioni, i nodi da 24 GB
    si saturassero troppo presto, valutare di **alzare** (non abbassare) la quota verso 80 GB
    per i modelli ≤ 1.500M.

