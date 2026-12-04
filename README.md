# Turbofan Anomaly Detection

**Unsupervised anomaly detection for predictive maintenance: Isolation Forest vs LSTM Autoencoder on NASA C-MAPSS turbofan data.**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

<!-- TODO: save a key plot (for example reconstruction error vs. cycles for one engine,
     anomaly threshold marked) as 03_plots/hero.png or docs/hero.png -->
<p align="center">
  <img src="03_plots/hero.png" alt="Reconstruction error rising before engine failure" width="640">
</p>

## Result in 10 seconds

The LSTM Autoencoder beats Isolation Forest on precision, recall and F1, with the largest gain in precision.

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Isolation Forest (optimized) | 0.579 | 0.844 | 0.687 |
| **LSTM Autoencoder (optimized)** | **0.812** | **0.859** | **0.834** |

*Measured on training data with an RUL threshold of 30. The test-set run is available through the evaluation scripts below.*

## What it does

Both models learn from sensor data without labeled failures and flag abnormal engine behavior. The project compares them head to head on the same dataset to see which one separates degraded engines better.

## Key features

- **Two approaches, one benchmark.** A classical model (Isolation Forest) against a deep model (LSTM Autoencoder).
- **Isolation Forest pipeline.** Rolling-mean smoothing and unit-specific z-score normalization.
- **LSTM Autoencoder pipeline.** Sliding-window sequences. Anomalies are flagged by reconstruction error.
- **Reproducible tuning.** Grid-search scripts for both models.
- **Separate train and test scripts** per model.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.14 |
| Classical ML | scikit-learn (Isolation Forest) |
| Deep learning | PyTorch 2.10 (LSTM Autoencoder) |
| Data and plots | pandas, numpy, matplotlib |
| Dataset | NASA C-MAPSS FD001 |

## Setup

```bash
git clone https://github.com/mohathecreator/anomalie_erkennung_projekt
cd anomalie_erkennung_projekt
pip install -r requirements.txt
```

Download the **C-MAPSS FD001** files from the [NASA Prognostics Data Repository](https://www.nasa.gov/Intelligent-Systems-Division/Discovery-and-Systems-Health/Pcoe/Pcoe-Data-Set-Repository/) (entry "Turbofan Engine Degradation Simulation") and place them in `02_data/`. See [Data and attribution](#data-and-attribution).

## Usage

| Step | Isolation Forest | LSTM Autoencoder |
|---|---|---|
| 1. Tune (optional) | `python 01_src/iso_forest/iso_forest_gridsearch.py` | `python 01_src/autoencoder/autoencoder_gridsearch.py` |
| 2. Train | `python 01_src/iso_forest/iso_forest_train.py` | `python 01_src/autoencoder/autoencoder_train.py` |
| 3. Evaluate on test set | `python 01_src/iso_forest/iso_forest_test.py` | `python 01_src/autoencoder/autoencoder_test.py` |

## Project structure

```text
01_src/          training, test and grid-search scripts per model
02_data/         C-MAPSS FD001 data
03_plots/        generated figures
04_notebooks/    exploration notebooks
```

## Roadmap

- [ ] Add the test-set results table next to the training-data results
- [ ] Add a hero plot and an English summary of the modeling choices
- [ ] Extend to FD002 to FD004 (multiple operating conditions and fault modes)
- [ ] Add a third baseline (for example One-Class SVM or a simple threshold rule)
- [ ] Add a short model comparison notebook

## Context

Course project for *Grundlagen Data Science und KI* at DHBW Mannheim. German documentation is available in the previous README version in the Git history.

## Data and attribution

This project uses the **C-MAPSS FD001** turbofan degradation data set, simulated data created by the NASA Ames Prognostics Center of Excellence. The data belongs to its creators and is not part of this project's license.

- Source: NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA. Entry: "Turbofan Engine Degradation Simulation".
- Reference: A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), Denver, CO, 2008.
- This project is independent. NASA does not endorse it.
- The data is used at your own risk. See `02_data/NOTICE.md`.

## License

The code in this repository (scripts, notebooks, models) is licensed under MIT. See [LICENSE](LICENSE). The MIT license does not apply to the NASA C-MAPSS data files.
