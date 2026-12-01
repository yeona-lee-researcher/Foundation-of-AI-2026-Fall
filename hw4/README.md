# DATA 37711 · Homework 4 · Elina Lee

The written solutions are in `HW4_Elina_Lee.pdf`. The editable source is `HW4_Elina_Lee.tex`. Python 3.12 was used for the numerical results.

| Questions | Report | Reproduction or evidence |
|---|---|---|
| 1(a–b) | p. 1 | Collider selection and admissions mixture example |
| 2(a–b) | p. 2 | Estimand, overlap and regression estimator |
| 2(c–d) | p. 2 | `problem2.py`, `results/att.json`, `results/bootstrap.csv` |
| 3(a–c) | p. 3 | Definitions, fitted models, `results/fairness.csv` |
| 3(d–e) | p. 4 | Graph factorization and comparison with sex |

From this directory:

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py --smoke
python run_all.py --problem all
```

Use `--problem 2` or `--problem 3` for individual analyses. The runner overwrites the corresponding result tables when rerun. The bootstrap uses six worker processes.

## Data and checks

- `data/psid_controls.txt` and `data/nswre74_treated.txt` are the raw LaLonde files used by the [assigned tutorial](https://github.com/vveitch/causality-tutorials/blob/main/ATE_Estimation_with_Machine_Learning.ipynb), from [imbens-raw](https://github.com/anishazaveri/austen_plots/tree/master/data/imbens-raw). The 500-tree outcome model uses a full-sample fit for the simple plug-in. The AIPTW comparator is the notebook's saved full-sample ATT output in the cell calling att_aiptw, before its overlap restriction.
- `data/fairness_data.csv.gz` is the supplied modified Adult table transcribed programmatically from the 780-page PDF. The extraction retained the header and 45,222 data rows. All rows had 105 fields; all 97 boolean input columns were parsed and the 8 numeric fields retained. No missing cells were present. pandas reads the compressed CSV directly.
- Training and testing share no row indices. FTU excludes the sensitive column, and the real-attribute run excludes synthetic Z throughout. Accuracy uses the probability threshold 0.5. Metric signs denote encoded group 1 minus group 0.
- The reported results use a fixed split and random seeds. Problem 2 refits the forest separately for each of 200 bootstrap draws. The PDF can be rebuilt from its TeX source with a standard LaTeX installation.
