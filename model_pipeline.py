"""
model_pipeline.py
-----------------
Care profiles of hospitalized diabetic patients (KMeans clustering).

Modular version of the Jupyter notebook. One function per pipeline step:

    prepare_data()   load and preprocess the data
    train_model()    train the model
    evaluate_model() evaluate the performance
    save_model()     save the trained model (joblib)
    load_model()     load a saved model

Design note: `time_in_hospital` is NOT a clustering input, so it can be used
as an independent outcome in the final check. No ICD-9 code is used.
"""

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
RANDOM_STATE = 42
DEFAULT_K = 3  # silhouette is best at k=3

# Discharge ids for death / hospice: these patients cannot be readmitted
EXCLUDED_DISCHARGE_IDS = [11, 13, 14, 19, 20, 21]

# Diagnosis (ICD-9), mostly-missing and constant columns
DROP_COLUMNS = [
    "diag_1",
    "diag_2",
    "diag_3",
    "weight",
    "payer_code",
    "medical_specialty",
    "examide",
    "citoglipton",
]

MEDS = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

# Three families: treatment, clinical, hospital use
FEATURES = [
    "age_mid",
    "num_lab_procedures",
    "num_medications",
    "number_diagnoses",
    "num_procedures_log",
    "number_outpatient_log",
    "number_emergency_log",
    "number_inpatient_log",
    "n_diab_meds",
    "n_med_changes",
    "insulin_used",
    "insulin_changed",
    "oral_used",
    "med_change",
    "a1c_tested",
    "a1c_high",
    "glu_tested",
    "glu_high",
    "adm_emergency",
    "adm_er_source",
]


def prepare_data(csv_path, scaler=None, test_size=0.2):
    """Load and preprocess the data.

    Steps: read the CSV, remove death/hospice encounters, keep one encounter
    per patient, drop unusable columns, build the 20 features, split into
    train/test and standardize.

    Parameters
    ----------
    csv_path : str
        Path to diabetic_data.csv.
    scaler : StandardScaler, optional
        If given (e.g. loaded from disk) it is used as is, otherwise a new
        one is fitted on the training set.
    test_size : float
        Share of patients in the test set.

    Returns
    -------
    Xtr, Xte : numpy arrays
        Scaled feature matrices (train and test).
    train, test : DataFrames
        All columns, used later to explain the clusters.
    scaler : StandardScaler
        The scaler used.
    """
    # load ('?' is a missing value, 'None' stays a value)
    df = pd.read_csv(csv_path, keep_default_na=False, na_values=["?"])

    # clean
    df = df[~df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_IDS)]
    df = df[df["gender"].isin(["Male", "Female"])]
    df = (
        df.sort_values("encounter_id")
        .drop_duplicates("patient_nbr", keep="first")
        .reset_index(drop=True)
    )
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    df["age_mid"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(int) + 5

    # features
    meds = [m for m in MEDS if m in df.columns]
    oral = [m for m in meds if m != "insulin"]
    # treatment
    df["n_diab_meds"] = (df[meds] != "No").sum(axis=1)
    df["n_med_changes"] = df[meds].isin(["Up", "Down"]).sum(axis=1)
    df["insulin_used"] = (df["insulin"] != "No").astype(int)
    df["insulin_changed"] = df["insulin"].isin(["Up", "Down"]).astype(int)
    df["oral_used"] = (df[oral] != "No").any(axis=1).astype(int)
    df["med_change"] = (df["change"] == "Ch").astype(int)
    # clinical
    df["a1c_tested"] = (df["A1Cresult"] != "None").astype(int)
    df["a1c_high"] = df["A1Cresult"].isin([">7", ">8"]).astype(int)
    df["glu_tested"] = (df["max_glu_serum"] != "None").astype(int)
    df["glu_high"] = df["max_glu_serum"].isin([">200", ">300"]).astype(int)
    # hospital use / admission
    df["adm_emergency"] = df["admission_type_id"].isin([1, 2]).astype(int)
    df["adm_er_source"] = (df["admission_source_id"] == 7).astype(int)
    # count variables are very skewed -> log transform
    for c in [
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "num_procedures",
    ]:
        df[c + "_log"] = np.log1p(df[c])

    # split and scale
    train_idx, test_idx = train_test_split(
        df.index, test_size=test_size, random_state=RANDOM_STATE
    )
    Xtr_df = df.loc[train_idx, FEATURES].astype(float)
    Xte_df = df.loc[test_idx, FEATURES].astype(float)
    if scaler is None:
        scaler = StandardScaler().fit(Xtr_df)
    Xtr, Xte = scaler.transform(Xtr_df), scaler.transform(Xte_df)
    return Xtr, Xte, df.loc[train_idx].copy(), df.loc[test_idx].copy(), scaler


def train_model(Xtr, k=DEFAULT_K):
    """Train the KMeans model.

    Parameters
    ----------
    Xtr : numpy array
        Scaled training matrix.
    k : int
        Number of clusters.

    Returns
    -------
    KMeans
        The fitted model.
    """
    return KMeans(k, n_init=30, random_state=RANDOM_STATE).fit(Xtr)


def evaluate_model(km, Xtr, Xte, verbose=True):
    """Evaluate the clustering with the silhouette score.

    The silhouette goes from -1 to 1: close to 1 means well-separated
    clusters, around 0 means overlapping clusters.

    Parameters
    ----------
    km : KMeans
        The fitted model.
    Xtr, Xte : numpy arrays
        Scaled train and test matrices.

    Returns
    -------
    dict
        silhouette_train and silhouette_test.
    """
    sil_train = silhouette_score(
        Xtr, km.predict(Xtr), sample_size=6000, random_state=RANDOM_STATE
    )
    sil_test = silhouette_score(
        Xte, km.predict(Xte), sample_size=6000, random_state=RANDOM_STATE
    )
    if verbose:
        print(f"k = {km.n_clusters}")
        print(f"Silhouette on train: {sil_train:.3f}")
        print(f"Silhouette on test:  {sil_test:.3f}")
    return {"silhouette_train": sil_train, "silhouette_test": sil_test}


def save_model(km, scaler, path="model.joblib"):
    """Save the trained KMeans model, the scaler and the feature list
    in one file with joblib."""
    joblib.dump({"kmeans": km, "scaler": scaler, "features": FEATURES}, path)


def load_model(path="model.joblib"):
    """Load a saved model.

    Returns
    -------
    dict
        Keys: 'kmeans', 'scaler', 'features'.
    """
    return joblib.load(path)


def predict(bundle, features):
    """Predict the care-profile cluster of one patient.

    Parameters
    ----------
    bundle : dict
        Output of load_model() (keys: 'kmeans', 'scaler', 'features').
    features : dict
        Value of each of the 20 features for one patient.

    Returns
    -------
    int
        Cluster number.
    """
    cols = bundle["features"]
    missing = [c for c in cols if c not in features]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    X = pd.DataFrame([[float(features[c]) for c in cols]], columns=cols)
    return int(bundle["kmeans"].predict(bundle["scaler"].transform(X))[0])
