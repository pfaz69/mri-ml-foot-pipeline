# Protocollo di sensibilità al seme (seed) e campionamento del dominio

Documento operativo (autorizzazione Paolo, 2026-11-15) per lo studio di **sensibilità alla scelta del punto seme** nella segmentazione per region growing, nel repository MRI-ML.

## Obiettivo

Quantificare quanto le metriche di confronto **Healthy (H) vs Osteoporosis (O)** dipendono dal seme casuale, mantenendo lo stesso algoritmo di crescita usato da Marco (BFS 4-connesso, tolleranza di intensità, riempimento buchi), ma **vincolata** al poligono di annotazione.

## Anatomia e lettere (A–E)

| Lettera | Regione (piede) |
|---------|-----------------|
| A | Calcagno |
| B | Astragalo |
| C | Cuboide |
| D | Piede (porzione tibiale) |
| E | Muscolo dietro la tibia |

Le lettere sono le stesse del pipeline `main_*` / `interactive_roi_segmentation_8.py`.

## Fase 1 — Annotazione manuale (una tantum)

**Tool:** `sampling_domain_annotator.py`

1. Avviare con i volumi in `Data/`:
   ```bash
   python sampling_domain_annotator.py --data-dir Data --sampling-dir Data_sampling
   ```
2. Per ogni soggetto, sequenza **T1/T2**, slice e lettera:
   - Selezionare la lettera (A–E).
   - Cliccare **4 angoli** del poligono (dominio di clamp).
   - Regolare **erosion k** (default **3**) per il dominio da cui campionare i semi.
   - Salvare con **Save** o tasto `s`.
3. Output in `Data_sampling/`, specchio di `Data/`:
   - `fse_{t1|t2}_sliceNN_{A-E}_domain.json` — vertici `(row, col)`, `erosion_k`, forma immagine.
   - `fse_{t1|t2}_sliceNN_{A-E}_domain_qc.png` — maschera poligono **downsampled** per controllo qualità.

**Regole:**

- **Clamp di crescita** = poligono completo (non eroso).
- **Dominio seme** = poligono eroso di `k` pixel (morphologia binaria 3×3, `k` iterazioni).
- Nessun NIfTI mascherato 4D; niente `MaskProcessor` / brush.
- Più slice per soggetto sono consentite; le metriche saranno mediate tra slice (come in `main_*`).

## Fase 2 — Batch headless

**Tool:** `run_seed_sensitivity.py`

```bash
python run_seed_sensitivity.py \
  --N 100 \
  --seed 42 \
  --tolerance 0.1 \
  --data-dir Data \
  --sampling-dir Data_sampling \
  --output seed_sensitivity_out \
  --metrics ncc
```

### Esecuzione locale (shell)

Per batch su macchina locale, con backend Matplotlib headless e cap opzionale della frequenza CPU (stile `run_sdm.sh`: `sudo tee` su tutti i `cpu*/cpufreq/scaling_max_freq`, ripristino in uscita), usare lo script in root **come utente normale**, con conda/venv attivo. Non usare `sudo ./run_seed_sensitivity.sh` — solo eventuale `sudo` per il cap sysfs.

```bash
chmod +x run_seed_sensitivity.sh   # opzionale
./run_seed_sensitivity.sh
CPU_CAP_MHZ=2500 ./run_seed_sensitivity.sh
SMOKE=1 ./run_seed_sensitivity.sh
```

Le variabili `N`, `SEED`, `DATA_DIR`, `SAMPLING_DIR`, `OUTPUT`, ecc. hanno gli stessi default di `run_seed_sensitivity.py`; `SMOKE=1` imposta `N=5` e output `seed_sensitivity_out_smoke`. Argomenti extra vengono inoltrati al Python (es. `--mock`). Opzionale: `PYTHON=python3.11` per forzare l’interprete.

### Region growing

- Primo timepoint, slice 2D, normalizzazione min–max su slice → [0, 1].
- BFS 4-connesso: vicini accodati solo **dentro il clamp**.
- Criterio: `|I − I_seme| ≤ tolerance` (default 0.1).
- `binary_fill_holes` sulla maschera finale.

### Campionamento del seme

Per ogni run `k = 0 … N−1`, soggetto, sequenza, slice e lettera:

1. `numpy.flatnonzero` sul dominio eroso (precalcolato una volta al caricamento).
2. `rng.choice` indipendente per (slice, lettera): **un solo seme e una sola crescita** per lettera nel run.
3. Crescita con clamp = poligono pieno.

La stessa maschera di una lettera è riusata da tutti i pannelli e tutte le metriche del run (es. la maschera A del pannello `A` è la stessa usata in `AD` e `A/E`). L'ordine di estrazione è deterministico (ordinato), quindi lo stesso `--seed` riproduce esattamente gli stessi semi.

Erosione del dominio seme: senza `--erosion-k` si usa l'`erosion_k` salvato in ogni JSON (default 3 dall'annotatore). Se `--erosion-k K` è specificato, **sovrascrive** il valore di tutti i JSON, così si può fare uno sweep su `k` senza ri-annotare (es. `--erosion-k 1`, `3`, `5` con output diversi). Il clamp di crescita resta sempre il poligono pieno.

### Pannelli e assi

- Default lettere **A, D, E** (modificabile con `--letters`).
- Pannelli (come `main_*`): combinazioni delle lettere diverse da E (es. A, D, AD), **E** da sola e rapporti **A/E, D/E, AD/E** se E è nelle lettere; senza E solo le combinazioni.
- Assi **TR** (T1) e **TE** (T2).

### Metriche

- Default: solo **NCC** (`1 − mean(z₁·z₂)` su curve temporali, ≥3 vicini in-maschera), allineata a `main_diff_curves.py`.
- `--metrics all`: aggiunge intensità (primo timepoint) e differenza locale (`main_diff_intensity.py`).

### Aggregazione

- Per soggetto/pannello/asse: media **non pesata** tra slice valide nel run.
- Se una slice fallisce (nessun seme, crescita vuota, lettera mancante per pannello **AD** o rapporti): **slice saltata** + log.
- Rapporti (es. `A/E`): come `plotting.compute_ratio_data` dei `main_*`, per soggetto = media(numeratore) / media(E) sulle stesse slice valide (dove numeratore ed E sono cresciuti); richiede media(E) > 0.
- Soggetto senza slice valide: **escluso** per quel pannello/run + log.
- Come nei `main_*`, un soggetto è usato solo se **entrambe** le sequenze sono disponibili (volume `fse_t1` e `fse_t2` con annotazioni valide); altrimenti è escluso sia da TR sia da TE + log.
- Annotazioni senza volume NIfTI corrispondente, con slice fuori range, forma immagine diversa o dominio eroso vuoto: scartate all'avvio + log.
- Livello coorte: per ogni run, medie H e O tra soggetti; poi riepilogo sugli **N** run in cui entrambi i gruppi sono presenti:
  - `mean_H`, `mean_O`: media tra run delle medie di gruppo;
  - `diff_O_minus_H` = `mean_O − mean_H`; `pct` = `100 · diff_O_minus_H / mean_H`;
  - `frac_runs_O_gt_H`: frazione di run con media O > media H;
  - `N_ok`: numero di run con H e O validi;
  - `n_H`, `n_O`: numero minimo di soggetti per gruppo tra i run validi (il log segnala se varia).

### Output

Directory `--output` (default `seed_sensitivity_out`):

| File | Contenuto |
|------|-----------|
| `seed_sensitivity_summary.csv` | Tabella riepilogo coorte |
| `seed_sensitivity_summary.json` | Config, righe per run, riepilogo |
| `seed_sensitivity.log` | Avvisi slice/soggetto scartati |

Ogni riga di `per_run` nel JSON contiene, oltre a `mean_H`/`mean_O`/`n_H`/`n_O`, anche `std_H`/`std_O` (deviazione standard campionaria, `ddof=1`; `null` con meno di 2 soggetti) e `values_H`/`values_O` (valore per soggetto, `{"H_004": ..., ...}`). Il CSV di riepilogo non cambia. I JSON prodotti prima di questa versione non hanno i valori per soggetto: per l'analisi del pattern va rilanciato il batch.

### Visualizzazione opzionale

`--viz-run n --viz-subject H_001` (0 ≤ n < N, `--viz-subject` obbligatorio): PNG con le maschere **effettivamente cresciute nel run n** per tutte le lettere annotate, sovrapposte allo **slice più nitido** tra quelli annotati (asse T1), con il contorno del poligono di clamp.

### Test senza dati reali

```bash
python run_seed_sensitivity.py --mock --N 5 --output /tmp/seed_mock_out
python -m pytest tests
```

`--mock` genera volumi e annotazioni sintetiche (lettere A, D, E su due slice) in una directory temporanea.

## Fase 3 — Analisi del pattern (conferma del pattern di Marco)

**Tool:** `analyze_seed_pattern.py`

Verifica se il pattern H vs O osservato da Marco si ripete nei run del batch. Legge `seed_sensitivity_out/seed_sensitivity_summary.json` (serve la versione con `values_H`/`values_O`).

```bash
./run_seed_sensitivity.sh                 # batch N=100 (rilanciare se il JSON è precedente)
python3 analyze_seed_pattern.py           # analisi, output in seed_sensitivity_out/
```

Opzioni principali:

| Opzione | Default | Significato |
|---------|---------|-------------|
| `--input` | `seed_sensitivity_out/seed_sensitivity_summary.json` | JSON del batch |
| `--output` | cartella di `--input` | Dove scrivere CSV/JSON |
| `--metric` | `ncc` | Metrica (`ncc`, `intensity`, `local_diff`; le ultime due richiedono `--metrics all` nel batch) |
| `--pattern` | vedi sotto | Voci `PANNELLO:ASSE:O>H` o `H>O`, separate da virgola |
| `--d-min` | `0.5` | Soglia su \|d\| di Cohen |
| `--alpha` | `0.05` | Soglia sul p-value di Mann-Whitney |
| `--references` | `Marco=Marcos_results,Alessandra=Alessandras_results` | Risultati di riferimento `NOME=CARTELLA` |
| `--no-references` | — | Non calcola le colonne di riferimento |
| `--no-scipy` | — | Forza il Mann-Whitney in approssimazione normale |
| `--mock` (`--N`) | — | Esegue prima `run_seed_sensitivity.py --mock` e poi l'analisi |

**Pattern di riferimento (default, segno atteso di O − H):**

- Rapporti NCC asse **TE** `A/E`, `D/E`, `AD/E`: **O > H**;
- Rapporti NCC asse **TR** `A/E`, `D/E`, `AD/E`: **H > O**;
- `A` e `D` asse **TE**: **O > H**.

Equivale a `--pattern "A/E:te:O>H,D/E:te:O>H,AD/E:te:O>H,A/E:tr:H>O,D/E:tr:H>O,AD/E:tr:H>O,A:te:O>H,D:te:O>H"`.

**Per ogni run e pannello/asse:**

- *d* di Cohen = (media O − media H) / SD pooled (`ddof=1`);
- p-value bilaterale del test di Mann-Whitney U (`scipy.stats.mannwhitneyu`; se scipy non è installato, approssimazione normale con correzione per ties e di continuità);
- il run **conferma** se il segno di O − H è quello atteso **e** (\|d\| ≥ `--d-min` **oppure** p < `--alpha`).

Sono considerati solo i run in cui entrambi i gruppi hanno almeno un soggetto (`N`).

**Output per pannello/asse** (tabella a schermo, `seed_pattern_analysis.csv`, `seed_pattern_analysis.json`):

- frazione di run che confermano, con intervallo di confidenza di Wilson al 95%;
- frazione di run con il segno atteso;
- *d* mediano con percentili 5–95, p-value mediano;
- *d* e p calcolati sui risultati esistenti di Marco e Alessandra (`*_results/comparison_results/`, valori per soggetto) per lo stesso pannello/asse, come confronto;
- verdetto per pannello: **CONFERMATO** se più della metà dei run conferma; verdetto complessivo a maggioranza dei pannelli.

**Riferimenti (NCC, calcolati sui JSON nel repository):**

| Pannello | Asse | Atteso | d Marco (p) | d Alessandra (p) |
|----------|------|--------|-------------|------------------|
| A/E | TE | O>H | +0.69 (0.23) | +0.26 (0.54) |
| D/E | TE | O>H | +0.63 (0.54) | −0.01 (0.59) |
| AD/E | TE | O>H | +0.73 (0.23) | +0.15 (1.00) |
| A/E | TR | H>O | −0.25 (0.63) | −0.35 (0.42) |
| D/E | TR | H>O | −0.22 (0.60) | −0.52 (0.25) |
| AD/E | TR | H>O | −0.09 (0.74) | −0.40 (0.27) |
| A | TE | O>H | +0.60 (0.25) | +0.49 (0.21) |
| D | TE | O>H | +0.40 (0.69) | +0.02 (0.67) |

Con le soglie di default, sui dati di Marco soddisferebbero il criterio solo `A/E`, `D/E`, `AD/E` e `A` in TE; nessun p-value di riferimento è < 0.05.

**Limite di interpretazione:** i 100 run ricampionano soltanto il **seme** del region growing sugli **stessi soggetti**. Misurano quindi la robustezza del pattern alla scelta del seme, **non** la variabilità dovuta al campionamento dei soggetti (per quella servirebbero bootstrap/permutazioni sui soggetti o una coorte indipendente). Una frazione alta di conferme non equivale a significatività a livello di popolazione.

## Git e dati locali

`Data_sampling/` è in `.gitignore`: le annotazioni restano sul disco del ricercatore, non nel repository.

## Workflow consigliato

1. Completare annotazioni su tutti i soggetti di interesse.
2. Eseguire batch con `N` grande (es. 100) e `seed` fissato per riproducibilità.
3. Analizzare CSV/JSON; usare `--viz-run` per controlli qualitativi spot-check.
4. Eseguire `python3 analyze_seed_pattern.py` per verificare il pattern H vs O sui run (Fase 3).