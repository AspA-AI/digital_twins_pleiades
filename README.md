# PLEIAData – Digital Twins (530.091), Submission 2: Modelling

Course project for **Digital Twins (530.091)**, Montanuniversität Leoben, WS 2026/27.
Group: Rehmet Yeshanew, Ana Lucía Quintero, Gajjar Akshaykumar · Supervisor: Negin Khalili

We clean and analyse the PLEIAData dataset of the Pleiades building (University of Murcia, 2021) and develop day-ahead forecasting models for the hourly electricity consumption (kWh) of the **monitored HVAC units** in each building block (A, B, C). Data-driven and physics-based/hybrid approaches are compared against two baseline models on the same test hours.

## Project structure

```text
digital_twins_pleiades/
├── Data/
│   ├── raw_data/
│   │   └── (PLEIAData source files)
│   └── prepared/
│       └── pleiadata_hourly.csv      # cleaned hourly dataset used for modelling
├── Notebooks/
│   ├── PLEIAData_EDA.ipynb           # data description, cleaning, preparation and EDA
│   └── Model_Training.ipynb          # forecasting models, training and evaluation
├── modules/
│   └── lstm_numpy.py                 # LSTM model implementation used in Model_Training.ipynb 
├── requirements.txt                  
└── README.md                         
```

The notebooks use relative paths such as `../Data/raw_data/` and `../Data/prepared/`. Run them with the working directory set to `Notebooks/`. Keep the folder name's capitalisation exactly as shown.

## Data

Download the `raw_data` folder of PLEIAData from [Zenodo](https://zenodo.org/records/7620136) (DOI: 10.5281/zenodo.7620136) into `Data/raw_data/`.

Files used: `data-cons.csv`, `data-hvac.csv`, `data-sensor.csv`, `MU62_dm.txt`, `relations-hvac.csv`, `relations-sensor.csv`, `data-presence.csv`, and `relations-presence.csv`. `data-CO2.csv` is not analysed, but it must be present because the EDA notebook lists its file size.

**Target definition:** `V22` in `data-cons.csv` is the aggregated consumption of the monitored HVAC units by block. It is not the total electricity consumption of the whole building.

## Installation and execution

Use Python 3.10 or later.

```bash
python -m venv .venv
# Activate the environment:
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Then, from the repository root, launch Jupyter:

```bash
jupyter notebook
```

Open `Notebooks/PLEIAData_EDA.ipynb`, set the notebook working directory to `Notebooks/` if your Jupyter setup does not do so automatically, and run all cells from top to bottom. This cleans the raw files and writes `Data/prepared/pleiadata_hourly.csv`.

Next, run `Notebooks/Model_Training.ipynb` from the same `Notebooks/` working directory. It reads the prepared CSV, fits the baselines and models, performs validation and test evaluation, and writes the twin architecture figure. The rolling-origin validation that includes the NumPy LSTM can take several minutes.

All random seeds are fixed where applicable (`random_state=0`, `seed=0`). Exact numerical reproducibility can still depend on package versions and the execution environment.

## Software

- Python 3.10 or later
- Dependencies listed in `requirements.txt`
- No deep-learning framework is required: the LSTM is implemented in NumPy in `modules/lstm_numpy.py`.

## Validation protocol

Chronological split: training from January to October 2021; test from 1 November to 17 December 2021. Model settings, tree-model input set and main model per block are selected by rolling-origin validation on March–October within the training period. The test period is reserved for one final evaluation. Scaling and model parameters are fitted on training data only. Outage hours and rows whose required lag inputs reach into outages are excluded.
