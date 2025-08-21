import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import timeit
import warnings
warnings.filterwarnings("ignore")

import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
st.title("Credit Card Fraud Detection")

# -------- Data loading (cached) --------
@st.cache_data(show_spinner=False)
def load_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)

csv_path = "credit card fraud.csv"  # adjust to your actual filename/path
try:
    df = load_data(csv_path)
except FileNotFoundError:
    st.error(f"CSV not found at: {csv_path}. Please verify the path/filename.")
    st.stop()
except Exception as e:
    st.exception(e)
    st.stop()

# Optional downsampling for speed during demos
if len(df) > 10000:
    df = df.sample(frac=0.1, random_state=48)

# -------- Sidebar controls --------
st.sidebar.header("Controls")

if st.sidebar.checkbox("Show dataframe preview"):
    st.write(df.head(100))
    st.write("Shape:", df.shape)
    st.write("Describe:", df.describe())

# Ensure target column exists
if "Class" not in df.columns:
    st.error("Column 'Class' not found in the dataset.")
    st.stop()

# Class balance
fraud = df[df.Class == 1]
valid = df[df.Class == 0]
val0 = df.Class.value_counts().get(0, 0)
val1 = df.Class.value_counts().get(1, 0)
outlier_percentage = (val1 / val0 * 100) if val0 > 0 else 0.0

if st.sidebar.checkbox("Show class balance"):
    st.write(f"Fraudulent transactions: {outlier_percentage:.3f}%")
    st.write("Fraud cases:", len(fraud))
    st.write("Valid cases:", len(valid))

# Features/labels
X = df.drop(columns=["Class"])
y = df["Class"]

# Train/test split
from sklearn.model_selection import train_test_split
test_size = st.sidebar.slider("Test set size", min_value=0.2, max_value=0.4, value=0.3, step=0.05)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y if y.nunique() > 1 else None
)

if st.sidebar.checkbox("Show train/test shapes"):
    st.write("X_train:", X_train.shape, "y_train:", y_train.shape)
    st.write("X_test:", X_test.shape, "y_test:", y_test.shape)

# -------- Models --------
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, classification_report, matthews_corrcoef, roc_auc_score

model_options = {
    "Extra Trees (tree ensemble)": ExtraTreesClassifier(random_state=42, n_estimators=300, n_jobs=-1),
    "Random Forest (tree ensemble)": RandomForestClassifier(random_state=42, n_estimators=300, n_jobs=-1),
    "Logistic Regression": LogisticRegression(max_iter=2000, n_jobs=-1),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
}

selected_model_name = st.sidebar.selectbox("Select algorithm", list(model_options.keys()), index=0)

# IMPORTANT: build the model instance fresh each time to avoid caching unhashables
def build_model(name: str):
    if name == "Extra Trees (tree ensemble)":
        return ExtraTreesClassifier(random_state=42, n_estimators=300, n_jobs=-1)
    if name == "Random Forest (tree ensemble)":
        return RandomForestClassifier(random_state=42, n_estimators=300, n_jobs=-1)
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, n_jobs=-1)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "SVM (RBF)":
        return SVC(kernel="rbf", probability=True, random_state=42)
    raise ValueError("Unknown model name")

model = build_model(selected_model_name)

# -------- Feature importance (tree models only) --------
# Avoid passing the model into a cached function to prevent UnhashableParamError.
# Instead, fit inside a non-cached function or make the model param "private" to the cache.

def compute_tree_feature_importance(model, X_train, y_train):
    model.fit(X_train, y_train)
    return getattr(model, "feature_importances_", None)

show_importance = st.sidebar.checkbox("Show feature importance (tree-based only)")
if show_importance:
    if any(tag in selected_model_name.lower() for tag in ["tree", "forest", "ensemble"]):
        importances = compute_tree_feature_importance(build_model(selected_model_name), X_train, y_train)
        if importances is not None:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(range(len(importances)), importances)
            ax.set_title("Feature Importance")
            ax.set_xlabel("Feature index")
            ax.set_ylabel("Importance")
            st.pyplot(fig)
        else:
            st.info("Selected model does not expose feature_importances_.")
    else:
        st.info("Enable a tree-based model (Extra Trees or Random Forest) to show feature importance.")

# -------- Class imbalance options --------
imb_choice = st.sidebar.selectbox("Imbalance handling", ["None", "SMOTE (oversample)"])
use_smote = imb_choice.startswith("SMOTE")

from imblearn.over_sampling import SMOTE

def compute_performance(model, X_train, y_train, X_test, y_test, use_smote=False):
    start_time = timeit.default_timer()

    X_tr, y_tr = (X_train, y_train)
    if use_smote:
        smt = SMOTE(random_state=42)
        X_tr, y_tr = smt.fit_resample(X_train, y_train)

    # Cross-val accuracy (quick)
    try:
        cv_acc = cross_val_score(model, X_tr, y_tr, cv=3, scoring="accuracy", n_jobs=-1).mean()
    except Exception:
        cv_acc = None

    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_test)

    # Probabilities for AUC if supported
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
    except Exception:
        y_proba = None

    cm = confusion_matrix(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None
    report = classification_report(y_test, y_pred, digits=4, output_dict=False)

    elapsed = timeit.default_timer() - start_time

    st.subheader("Results")
    if cv_acc is not None:
        st.write(f"CV Accuracy (3-fold): {cv_acc:.4f}")
    st.write("Confusion Matrix:")
    st.write(cm)
    st.write(f"Matthews Corrcoef: {mcc:.4f}")
    if auc is not None:
        st.write(f"ROC AUC: {auc:.4f}")
    st.text("Classification Report:")
    st.text(report)
    st.write(f"Execution time: {elapsed/60:.2f} minutes")

if st.sidebar.button("Run model"):
    # Build a fresh model instance for training to avoid any caching/hash issues
    train_model = build_model(selected_model_name)
    compute_performance(train_model, X_train, y_train, X_test, y_test, use_smote=use_smote)

# Footer note
st.caption("Note: Deprecated st.cache replaced by st.cache_data/st.cache_resource. Avoid caching unhashable model instances.")
