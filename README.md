# MRI-ML — Foot MRI analysis (Healthy vs. Osteoporosis)

[![DOI](https://zenodo.org/badge/DOI/10.XXXX/zenodo.XXXXXX.svg)](https://doi.org/10.XXXX/zenodo.XXXXXX)

Software di ricerca per analizzare volumi MRI del piede (sequenze FSE T1/T2 in formato NIfTI 4D) e confrontare soggetti **Healthy (H)** e **Osteoporosis (O)** tramite ROI nelle regioni A–E: intensità media, differenza locale, dissimilarità temporale (NCC) e rapporti normalizzati per E.

> **Questo deposito contiene solo il codice e la documentazione.**  
> **Non sono inclusi:** volumi MRI, maschere di segmentazione, annotazioni `Data_sampling/`, metadati clinici, né file JSON con metriche per singolo soggetto.  
> Per richieste di accesso ai dati (ove consentito dal titolare dello studio e dall'etica), contattare l'autore (vedi `CITATION.cff`).

## Table of Contents

1. [Citation & license](#citation--license)
2. [Requirements](#requirements)
3. [Data layout (local only)](#data-layout-local-only)
4. [Quick start without real data](#quick-start-without-real-data)
5. [Script guide — what to run](#script-guide--what-to-run)
6. [Seed-sensitivity sampling](#seed-sensitivity-sampling-optional)
7. [Typical workflow](#typical-workflow)
8. [Documentation](#documentation)
9. [Authors](#authors)

---

## Citation & license

Se usi questo software, cita il deposito Zenodo (DOI in badge sopra) e, se applicabile, il documento metodi in `docs/recap-analisi-mri/`.

Esempio (aggiornare con DOI reale):

> Fazzini P. MRI-ML: Foot MRI analysis pipeline for Healthy vs. Osteoporosis. Zenodo. https://doi.org/10.XXXX/zenodo.XXXXXX

Vedi `CITATION.cff`. Codice sotto **MIT**; vedi `LICENSE`. I dati dello studio restano soggetti a vincoli separati.

---

## Requirements

- Python **3.10+** consigliato (3.8+ per la maggior parte degli script)
- `pip install -r requirements.txt`
- Per GUI matplotlib: display X11 oppure headless (`MPLBACKEND=Agg`, come in `run_seed_sensitivity.sh`)
- `tkinter` per `interactive_roi_segmentation_8.py` e `segmentation_viewer.py` (spesso incluso nella distro Python)
- TeX Live / MiKTeX solo se compili report LaTeX generati localmente

| Package | Used by |
|---------|---------|
| `numpy`, `scipy`, `matplotlib`, `nibabel` | quasi tutti gli script |
| `scikit-learn` | clustering, classificatori sperimentali |
| `scikit-image` | `segmentation.py`, contour opzionali in ROI |
| `pandas` | `cluster_nature_analysis_4.py`, legacy `clusters_with_masks_*` |
| `kneed` | opzionale, legacy KneeLocator in `clusters_with_masks_5.py` |
| `pytest` | `tests/` |

I moduli `classifyier_*.py` richiedono **TensorFlow** (non in `requirements.txt` di default).

---

## Data layout (local only)

```
Data/
├── Healthy/NNN/dwi/fse_t1.nii(.gz), fse_t2.nii(.gz)
└── Osteoporosis/NNN/dwi/...
```

Maschere manuali in `Data_s/` (`fse_{t1|t2}_slice{NN}_{A..E}.nii`). Annotazioni seed-sensitivity in `Data_sampling/` (protocollo: `docs/protocollo-sampling-seme.md`).

---

## Quick start without real data

```bash
python -m pytest tests/
python run_seed_sensitivity.py --mock --N 5 --output /tmp/seed_mock_out
python analyze_seed_pattern.py --mock --N 5 --output /tmp/seed_pattern_mock
```

---

## Script guide — what to run

| Group | Scripts | When to use |
|-------|---------|-------------|
| **Core pipeline** | `interactive_roi_segmentation_8.py` → `segmentation_viewer.py` → `main_intensity.py`, `main_diff_intensity.py`, `main_diff_curves.py` (+ `data_loading.py`, `plotting.py`) | Maschere A–E in `Data_s/`, poi analisi H vs O → JSON + PNG locali. |
| **Reporting** | `compare_dissimilarity_results_2.py`, `build_report.py` | Confronto multi-pannello da JSON; `build_report.py` genera LaTeX da due cartelle di risultati **locali** (non incluse nel repo). |
| **Seed-sensitivity** | `sampling_domain_annotator.py` → `run_seed_sensitivity.py` → `analyze_seed_pattern.py` | Variabilità del seme di region growing; vedi sotto. |
| **Exploration** | `unsupervised_clustering.py`, `cluster_nature_analysis_4.py`, `segmentation.py` | Clustering su volumi interi o segmentazione automatica calcagno. |
| **Legacy** | `intensity_unified_0.py`, `clusters_unified_0.py`, `clusters_with_masks_4.py`, `clusters_with_masks_5.py` | Riprodurre analisi precedenti; preferire `main_*.py` per nuovo lavoro. |
| **Experimental ML** | `classifyier_Conv3D_3.py`, `classifyier_simple_2.py`, `generate_syntetic.py` | Tracce sperimentali, non parte del flusso ROI standard. |
| **Utilities** | `reorganize_data.py`, `visualize_img_*.py`, `EXE/` | Ispezione volumi, packaging Windows ROI; **non** richiedono `Metadata/` nel repository. |

---

## Seed-sensitivity sampling (optional)

Protocollo completo (italiano): [`docs/protocollo-sampling-seme.md`](docs/protocollo-sampling-seme.md).

```bash
python sampling_domain_annotator.py --data-dir Data --sampling-dir Data_sampling --erosion-k 3
./run_seed_sensitivity.sh   # oppure python run_seed_sensitivity.py ...
python analyze_seed_pattern.py --input seed_sensitivity_out/seed_sensitivity_summary.json
```

L'annotatore mostra `docs/assets/roi-letters-reference-foot.png` per le lettere A–E. Logica condivisa: `region_growing.py`.

`analyze_seed_pattern.py` accetta percorsi a JSON di riferimento tramite `--references` (default nel codice punta a cartelle locali `Marcos_results/` / `Alessandras_results/` se presenti sul disco).

---

## Typical workflow

```
Raw NIfTI (Data/) → interactive_roi_segmentation_8.py → Data_s/
       → segmentation_viewer.py (QC)
       → main_intensity.py / main_diff_intensity.py / main_diff_curves.py
       → compare_dissimilarity_results_2.py (opzionale)
```

Diagramma ASCII completo e dettaglio parametri `main_*.py`: consultare la documentazione storica nel repository privato o i docstring negli script.

---

## Documentation

| Documento | Contenuto |
|-----------|-----------|
| `docs/protocollo-sampling-seme.md` | Protocollo seed-sensitivity |
| `docs/recap-analisi-mri/` | Recap metodi e figure aggregate (PDF/TeX) |

Le figure in `docs/recap-analisi-mri/media/` sono **grafici aggregati** (H vs O). JSON per soggetto degli annotatori storici **non** sono distribuiti in questa release.

---

## Authors

- **Paolo Fazzini**

Aggiornare affiliazione e coautori in `CITATION.cff` prima del deposito Zenodo definitivo.

## Changelog (public release)

- **v1.0.0** — Prima release open-source del solo codice; esclusi `Metadata/` e JSON per soggetto; DOI Zenodo (placeholder fino a registrazione).