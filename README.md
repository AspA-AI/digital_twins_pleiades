# Digital Twins on the PLEIAData Dataset

Course project for **Digital Twins (530.091)**, Montanuniversität Leoben, WS 2026/27.
Group: Rehmet Yeshanew, Ana Lucía Quintero · Supervisor: Negin Khalili

We clean and analyse the PLEIAData dataset of the Pleiades building (University of Murcia, 2021) and build models that forecast the hourly electricity use of its three blocks.

Dataset: <https://zenodo.org/records/7620136>

## Requirements

* Python 3.10 or newer
* Jupyter (Notebook or JupyterLab)
* Packages: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn` (listed in `requirements.txt`)

## Project structure

```
digital_twins_pleiades/
├── Data/
│   ├── raw_data/            raw files from Zenodo
│   ├── processed_data/      processed files from Zenodo
│   └── prepared/            pleiadata_hourly.csv (created by PLEIAData_EDA.ipynb)
├── Notebooks/
│   ├── PLEIAData_EDA.ipynb      data description, cleaning, preparation, EDA
│   ├── Model_Training.ipynb     modelling experiments
│   ├── data_exploration.ipynb   earlier tour of the processed files
│   └── eda_analysis.ipynb       earlier EDA (old version, not maintained)
├── modules/
│   └── lstm_numpy.py        LSTM model used by Model_Training.ipynb
├── requirements.txt
└── README.md
```

## File paths

All paths are relative to the `Notebooks/` folder.

| Notebook | Reads | Writes |
|---|---|---|
| `PLEIAData_EDA.ipynb` | `../Data/raw_data/` | `../Data/prepared/pleiadata_hourly.csv` |
| `Model_Training.ipynb` | `../Data/prepared/pleiadata_hourly.csv`, `../modules/lstm_numpy.py` | – |
| `data_exploration.ipynb` | `../Data/processed_data/` | – |

## How to run

1. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the dataset from Zenodo and put the raw files in `Data/raw_data/` and the processed files in `Data/processed_data/`.
3. Start Jupyter and open the `Notebooks/` folder:
   ```bash
   jupyter lab
   ```
4. Run `PLEIAData_EDA.ipynb` first – it creates `Data/prepared/pleiadata_hourly.csv`.
5. Run `Model_Training.ipynb`.
