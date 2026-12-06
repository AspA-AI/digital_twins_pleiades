# Digital Twins on the PLEIAData Dataset

Course project for **Digital Twins (530.091)**, Montanuniversität Leoben, WS 2026/27.
Group: Rehmet Yeshanew, Ana Lucía Quintero · Supervisor: Negin Khalili

We clean and analyse the PLEIAData dataset of the Pleiades building (University of Murcia, 2021) and build models that forecast the hourly electricity use of its three blocks.

## Requirements

* Python 3.10 or newer
* Jupyter (Notebook or JupyterLab)
* Packages: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn` (listed in `requirements.txt`)

## Project structure

```
digital_twins_pleiades/
├── Data/
│   └── prepared/
│       └── pleiadata_hourly.csv     cleaned hourly table used for modelling
├── Notebooks/
│   ├── PLEIAData_EDA.ipynb          data description, cleaning, preparation, EDA
│   ├── Model_Training.ipynb         modelling experiments
│   ├── data_exploration.ipynb       earlier tour of the dataset files
│   └── eda_analysis.ipynb           earlier EDA (old version, not maintained)
├── modules/
│   └── lstm_numpy.py                LSTM model used by Model_Training.ipynb
├── requirements.txt
└── README.md
```

The repository contains only the cleaned table. The full dataset is not included because of its size; it can be downloaded from Zenodo: <https://zenodo.org/records/7620136>.

## File paths

All paths are relative to the `Notebooks/` folder.

| Notebook | Reads | Writes |
|---|---|---|
| `Model_Training.ipynb` | `../Data/prepared/pleiadata_hourly.csv`, `../modules/lstm_numpy.py` | – |
| `PLEIAData_EDA.ipynb` | full dataset in `../Data/raw_data/` (download needed) | `../Data/prepared/pleiadata_hourly.csv` |
| `data_exploration.ipynb` | full dataset in `../Data/processed_data/` (download needed) | – |

## How to run

1. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Start Jupyter and open the `Notebooks/` folder:
   ```bash
   jupyter lab
   ```
3. Run `Model_Training.ipynb`. It uses the cleaned table that is already in the repository.

To reproduce the cleaning as well, download the dataset from Zenodo, put its raw files in `Data/raw_data/`, and run `PLEIAData_EDA.ipynb` first; it recreates `Data/prepared/pleiadata_hourly.csv`.
