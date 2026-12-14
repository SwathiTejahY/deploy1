#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
IoT IDS CNN–BiLSTM execution pipeline
Converted from IoT_IDS_CNN_BiLSTM_Colab_Execution_Panel.ipynb.

Run with Streamlit (streamlit run streamlit_app.py). Upload your benchmark
CSV through the application. The dataset does not need to be stored in GitHub.
"""

# NOTE: Notebook-only display/HTML dashboard cells are represented by
# console progress messages in this .py version.


# # Reproducible IoT Intrusion Detection: CNN–BiLSTM + L1 Feature Selection
# 
# This Colab notebook implements an **executable approximation of the method described in the uploaded manuscript**:
# 
# 1. Load one dataset CSV (run each benchmark separately).
# 2. Split into train / validation / test (70 / 15 / 15) before fitting any data-dependent transform.
# 3. Impute, encode and scale using training data only.
# 4. Select features using an L1-regularized multinomial logistic model fitted on training data only.
# 5. Optionally balance the **training partition only**.
# 6. Train a 1D-CNN + BiLSTM classifier.
# 7. Evaluate on the untouched test partition and save outputs.
# 
# ## Important reproducibility limits from the manuscript
# 
# The manuscript does **not** provide the exact dataset files/releases, final feature list, sequence grouping key, sequence length/stride, full neural-network hyperparameters, split indices, checkpoints, or prediction files. It also describes the BiLSTM's temporal interpretation as conditional on genuine ordered sequences. Therefore, this notebook is a transparent starting implementation, **not a claim to reproduce the manuscript's reported scores**.
# 
# By default, each record's selected features are treated as an ordered feature sequence for the CNN–BiLSTM input. This makes the model executable on ordinary tabular CSVs, but it does **not** establish temporal learning. For a defensible temporal experiment, construct sequences from records ordered within a session/host/capture window and ensure no sequence crosses train/validation/test boundaries.
# 
# The comparison values in the manuscript (LSORD vs CNN+LSTM) are author-reported comparison figures, not outputs this notebook can reproduce without the original models, data partitions and prediction artifacts. This notebook trains the manuscript's described RCNN/CNN–BiLSTM-style pipeline instead.
# 
# **Run all cells from top to bottom.**


# Dependencies (install once): pip install imbalanced-learn tensorflow scikit-learn pandas matplotlib seaborn joblib
# In Colab, run: !pip -q install imbalanced-learn

import os, json, random, warnings, joblib
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

st.set_page_config(page_title="IoT IDS CNN–BiLSTM", layout="wide")
st.title("IoT Intrusion Detection — CNN–BiLSTM")
st.caption("Upload one benchmark CSV to run the training and evaluation pipeline.")

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, f1_score
)
from imblearn.over_sampling import RandomOverSampler, SMOTE

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow:", tf.__version__)
print("GPU devices:", tf.config.list_physical_devices("GPU"))


# ## Live execution panel\nRun the notebook from top to bottom. The panel below updates each stage as its cell starts and finishes. A stage is marked **Completed** only after that cell runs without an exception; if a cell fails, it remains Running, so inspect the error output before continuing.

# Console execution panel (the notebook version uses a live HTML panel)
EXECUTION_STEPS = [
    "Environment and libraries", "Dataset upload and inspection",
    "Data validation and label preparation", "Train / validation / test split",
    "Training-only preprocessing", "L1 feature selection",
    "Training-only class balancing", "CNN–BiLSTM model construction",
    "Model training and validation", "Training-curve visualization",
    "Held-out test evaluation", "Confusion matrix",
    "Save model and experiment artifacts"
]
_execution_state = {name: "Waiting" for name in EXECUTION_STEPS}

def mark_step(step_name, state):
    _execution_state[step_name] = state
    done = sum(v == "Completed" for v in _execution_state.values())
    print(f"\\n[EXECUTION PANEL] {done}/{len(EXECUTION_STEPS)} steps completed")
    st.sidebar.subheader("Execution progress")
    st.sidebar.progress(done / len(EXECUTION_STEPS))
    for i, (name, status) in enumerate(_execution_state.items(), 1):
        icon = "✓" if status == "Completed" else ("✕" if status == "Failed" else "…")
        st.sidebar.write(f"{icon} {i:02d}. {name}: {status}")

mark_step("Environment and libraries", "Completed")

# ## 2. Configure the experiment
# 
# Edit `LABEL_COLUMN` to match the target column in your CSV. Optionally list identifier columns that should not be used as predictive inputs (for example, flow IDs or raw row IDs). Do not guess a target column: inspect the uploaded CSV first.



# REQUIRED USER SETTINGS
LABEL_COLUMN = "Label"       # <-- change to your CSV's target column name
DROP_COLUMNS = []            # e.g. ["Flow ID", "Source IP", "Destination IP"]
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15       # fraction of the full dataset
USE_OVERSAMPLING = False     # set True to balance training data only
OVERSAMPLING_METHOD = "random"  # "random" or "smote"
MAX_SMOTE_NEIGHBORS = 5

# Model settings: record these values in your experiment report.
EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.30
CONV_FILTERS = 64
KERNEL_SIZE = 3
BILSTM_UNITS = 64
PATIENCE = 5

# Optional: use a subset while debugging. Set None for all rows.
MAX_ROWS = None


# ## 3. Upload and inspect the CSV
# 
# Upload one dataset file at a time. Run separate experiments for KDDCup99, NSL-KDD and CIC-IDS2017; do not concatenate different benchmark schemas without a documented mapping.

# Streamlit dataset upload
uploaded_file = st.file_uploader(
    "Upload your IoT intrusion-detection dataset (CSV)",
    type=["csv"],
    help="Upload one dataset at a time. Large datasets may take longer to process."
)
if uploaded_file is None:
    st.info("Upload a CSV file to begin. The dataset does not need to be stored in GitHub.")
    st.stop()

CSV_PATH = uploaded_file.name
try:
    df = pd.read_csv(uploaded_file, low_memory=False)
    # CIC-IDS2017 headers may contain leading/trailing spaces, e.g. " Label".
    # Normalize headers so LABEL_COLUMN="Label" matches correctly.
    df.columns = df.columns.astype(str).str.strip()
except Exception as exc:
    st.error(f"Could not read the uploaded CSV: {exc}")
    st.stop()

if MAX_ROWS is not None:
    df = df.sample(n=min(MAX_ROWS, len(df)), random_state=SEED)

st.write("**File:**", CSV_PATH)
st.write("**Shape:**", df.shape)
st.dataframe(df.head(), use_container_width=True)
st.write("**Columns:**", df.columns.tolist())
st.write("**Missing values (top 20):**")
st.dataframe(df.isna().sum().sort_values(ascending=False).head(20), use_container_width=True)


mark_step("Dataset upload and inspection", "Completed")


# ## 4. Validate labels and prepare features
# 
# This cell removes rows with missing labels, removes exact duplicate rows, and drops user-specified identifiers. Review the label counts and class names carefully. The manuscript's displayed CIC-IDS2017 comparison table uses the labels Benign, DDoS, DoS, U2R, R2L and malware; those labels/frequencies should not be assumed to match a standard CIC-IDS2017 release without checking the actual CSV and mapping.



mark_step("Data validation and label preparation", "Running")
if LABEL_COLUMN not in df.columns:
    raise KeyError(
        f"LABEL_COLUMN={LABEL_COLUMN!r} not found. Available columns: {df.columns.tolist()}"
    )

df = df.drop_duplicates().copy()
df = df.dropna(subset=[LABEL_COLUMN]).copy()
df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip()

drop_existing = [c for c in DROP_COLUMNS if c in df.columns and c != LABEL_COLUMN]
X_df = df.drop(columns=[LABEL_COLUMN] + drop_existing).copy()
y_text = df[LABEL_COLUMN].copy()

# Convert +/-inf to missing; non-numeric object columns are treated as categorical.
X_df = X_df.replace([np.inf, -np.inf], np.nan)

# Remove columns that are entirely missing and constant columns.
all_missing = X_df.columns[X_df.isna().all()].tolist()
if all_missing:
    X_df = X_df.drop(columns=all_missing)

constant_cols = [c for c in X_df.columns if X_df[c].nunique(dropna=True) <= 1]
if constant_cols:
    X_df = X_df.drop(columns=constant_cols)

if X_df.shape[1] == 0:
    raise ValueError("No usable feature columns remain after dropping IDs/empty/constant columns.")

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_text)

print("Feature matrix:", X_df.shape)
print("Classes:", list(label_encoder.classes_))
print(pd.Series(y_text).value_counts().rename_axis("Class").to_frame("Count"))


mark_step("Data validation and label preparation", "Completed")


# ## 5. Split before preprocessing (70/15/15)
# 
# Stratification is used where possible. Every class needs enough samples to appear in all three partitions. If the split fails, inspect rare classes and choose a documented alternative rather than silently merging labels.



mark_step("Train / validation / test split", "Running")
# First hold out 15% test; then hold out 15% of the full data as validation
# from the remaining 85%.
X_train_df, X_temp_df, y_train, y_temp = train_test_split(
    X_df, y, test_size=(TEST_SIZE + VALIDATION_SIZE),
    random_state=SEED, stratify=y
)

relative_test_fraction = TEST_SIZE / (TEST_SIZE + VALIDATION_SIZE)
X_val_df, X_test_df, y_val, y_test = train_test_split(
    X_temp_df, y_temp, test_size=relative_test_fraction,
    random_state=SEED, stratify=y_temp
)

print("Train:", X_train_df.shape, "Validation:", X_val_df.shape, "Test:", X_test_df.shape)
print("Train class counts:", np.bincount(y_train))
print("Validation class counts:", np.bincount(y_val))
print("Test class counts:", np.bincount(y_test))


mark_step("Train / validation / test split", "Completed")


# ## 6. Training-only preprocessing
# 
# Numeric columns are median-imputed and standardized. Categorical columns are mode-imputed and one-hot encoded. The `ColumnTransformer` is fitted on training data only and then applied unchanged to validation/test data.



mark_step("Training-only preprocessing", "Running")
numeric_cols = X_train_df.select_dtypes(include=["number", "bool"]).columns.tolist()
categorical_cols = [c for c in X_train_df.columns if c not in numeric_cols]

try:
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:  # compatibility with older scikit-learn
    onehot = OneHotEncoder(handle_unknown="ignore", sparse=False)

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", onehot)
])

transformers = []
if numeric_cols:
    transformers.append(("num", numeric_pipe, numeric_cols))
if categorical_cols:
    transformers.append(("cat", categorical_pipe, categorical_cols))

preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

X_train = preprocessor.fit_transform(X_train_df)
X_val = preprocessor.transform(X_val_df)
X_test = preprocessor.transform(X_test_df)

X_train = np.asarray(X_train, dtype=np.float32)
X_val = np.asarray(X_val, dtype=np.float32)
X_test = np.asarray(X_test, dtype=np.float32)

print("After encoding:", X_train.shape, X_val.shape, X_test.shape)


mark_step("Training-only preprocessing", "Completed")


# ## 7. L1-regularized feature selection (training data only)
# 
# A multinomial L1 logistic-regression selector is fitted only on the training partition. This is the executable feature-selection analogue specified in the revised manuscript. The validation and test sets are transformed using the same selected-feature mask.



mark_step("L1 feature selection", "Running")
l1_selector_model = LogisticRegression(
    penalty="l1",
    solver="saga",
    C=1.0,
    multi_class="multinomial",
    max_iter=2000,
    class_weight=None,
    random_state=SEED,
    n_jobs=-1
)

l1_selector = SelectFromModel(
    estimator=l1_selector_model,
    threshold="mean"
)
l1_selector.fit(X_train, y_train)

support_mask = l1_selector.get_support()
if support_mask.sum() == 0:
    warnings.warn("L1 selector selected zero features; retaining all encoded features.")
    support_mask = np.ones(X_train.shape[1], dtype=bool)

X_train_sel = X_train[:, support_mask]
X_val_sel = X_val[:, support_mask]
X_test_sel = X_test[:, support_mask]

print(f"Selected {support_mask.sum()} of {len(support_mask)} encoded features.")


mark_step("L1 feature selection", "Completed")


# ## 8. Optional training-only class balancing
# 
# Oversampling is applied only to the training partition. `random` is the safer default for mixed data after one-hot encoding. SMOTE interpolates encoded vectors and may create fractional one-hot values; use it only when that representation is justified for your dataset. Do not oversample validation or test data.



mark_step("Training-only class balancing", "Running")
X_fit, y_fit = X_train_sel, y_train

if USE_OVERSAMPLING:
    if OVERSAMPLING_METHOD.lower() == "random":
        sampler = RandomOverSampler(random_state=SEED)
    elif OVERSAMPLING_METHOD.lower() == "smote":
        counts = np.bincount(y_train)
        min_count = counts[counts > 0].min()
        if min_count < 2:
            raise ValueError("SMOTE needs at least 2 training examples in every class.")
        k = min(MAX_SMOTE_NEIGHBORS, int(min_count - 1))
        sampler = SMOTE(random_state=SEED, k_neighbors=k)
    else:
        raise ValueError("OVERSAMPLING_METHOD must be 'random' or 'smote'.")

    X_fit, y_fit = sampler.fit_resample(X_train_sel, y_train)
    X_fit = np.asarray(X_fit, dtype=np.float32)
    y_fit = np.asarray(y_fit, dtype=np.int64)

print("Training counts before:", np.bincount(y_train))
print("Training counts used:", np.bincount(y_fit))
print("Validation counts (unchanged):", np.bincount(y_val))
print("Test counts (unchanged):", np.bincount(y_test))


mark_step("Training-only class balancing", "Completed")


# ## 9. Build the CNN–BiLSTM classifier
# 
# The implementation below applies Conv1D feature extraction followed by a bidirectional LSTM and a softmax classification head. It treats the selected feature vector as a sequence of feature positions. **Unless your data are converted into real time-ordered flow/session sequences, this BiLSTM is not learning temporal dependencies.** The manuscript does not specify the exact filters, kernels, recurrent units, dropout, sequence length or stride; the values below are explicit starter settings, not recovered original settings.



mark_step("CNN–BiLSTM model construction", "Running")
n_features = X_fit.shape[1]
n_classes = len(label_encoder.classes_)

if n_features < 2:
    raise ValueError("At least 2 selected features are needed for this Conv1D/BiLSTM setup.")

def build_cnn_bilstm(n_features, n_classes):
    inputs = tf.keras.Input(shape=(n_features, 1), name="feature_sequence")
    x = tf.keras.layers.Conv1D(
        filters=CONV_FILTERS,
        kernel_size=KERNEL_SIZE,
        padding="same",
        activation="relu",
        name="conv1d"
    )(inputs)
    if n_features >= 4:
        x = tf.keras.layers.MaxPooling1D(pool_size=2, name="max_pool")(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(BILSTM_UNITS, return_sequences=False),
        name="bilstm"
    )(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE, name="dropout")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense")(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax", name="class_probabilities")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="CNN_BiLSTM_IDS")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

model = build_cnn_bilstm(n_features, n_classes)
model.summary()


mark_step("CNN–BiLSTM model construction", "Completed")


# ## 10. Train with validation monitoring
# 
# The test set is not used for model selection. Early stopping monitors validation loss and restores the best validation checkpoint.



mark_step("Model training and validation", "Running")
X_fit_seq = X_fit.reshape((-1, n_features, 1))
X_val_seq = X_val_sel.reshape((-1, n_features, 1))
X_test_seq = X_test_sel.reshape((-1, n_features, 1))

class PanelEpochCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        print(
            f"Epoch {epoch + 1}: "
            f"loss={logs.get('loss', float('nan')):.4f}, "
            f"val_loss={logs.get('val_loss', float('nan')):.4f}, "
            f"accuracy={logs.get('accuracy', float('nan')):.4f}, "
            f"val_accuracy={logs.get('val_accuracy', float('nan')):.4f}"
        )

callbacks = [
    PanelEpochCallback(),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=max(2, PATIENCE // 2),
        min_lr=1e-6,
        verbose=1
    )
]

history = model.fit(
    X_fit_seq, y_fit,
    validation_data=(X_val_seq, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)


mark_step("Model training and validation", "Completed")


# ## 11. Plot training curves



mark_step("Training-curve visualization", "Running")
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(history.history["accuracy"], label="Training accuracy")
axes[0].plot(history.history["val_accuracy"], label="Validation accuracy")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(history.history["loss"], label="Training loss")
axes[1].plot(history.history["val_loss"], label="Validation loss")
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].legend()
plt.tight_layout()
st.pyplot(fig, clear_figure=True)


mark_step("Training-curve visualization", "Completed")


# ## 12. Final held-out test evaluation
# 
# All reported test metrics below are computed from the untouched test partition. Macro and weighted averages are both shown because class imbalance can make accuracy alone misleading.



mark_step("Held-out test evaluation", "Running")
test_probabilities = model.predict(X_test_seq, batch_size=BATCH_SIZE, verbose=1)
y_pred = np.argmax(test_probabilities, axis=1)

accuracy = accuracy_score(y_test, y_pred)
macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
    y_test, y_pred, average="macro", zero_division=0
)
weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
    y_test, y_pred, average="weighted", zero_division=0
)

print(f"Test accuracy:       {accuracy:.6f}")
print(f"Macro precision:     {macro_p:.6f}")
print(f"Macro recall:        {macro_r:.6f}")
print(f"Macro F1:             {macro_f1:.6f}")
print(f"Weighted precision:  {weighted_p:.6f}")
print(f"Weighted recall:     {weighted_r:.6f}")
print(f"Weighted F1:          {weighted_f1:.6f}")

report_dict = classification_report(
    y_test, y_pred,
    labels=np.arange(n_classes),
    target_names=[str(c) for c in label_encoder.classes_],
    zero_division=0,
    digits=4,
    output_dict=True
)
report_df = pd.DataFrame(report_dict).transpose()

st.subheader("Test-set metrics")
metric_cols = st.columns(4)
metric_cols[0].metric("Accuracy", f"{accuracy:.4f}")
metric_cols[1].metric("Macro F1", f"{macro_f1:.4f}")
metric_cols[2].metric("Weighted F1", f"{weighted_f1:.4f}")
metric_cols[3].metric("Macro recall", f"{macro_r:.4f}")

st.subheader("Classification report")
st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)

print("\nClassification report:")
print(classification_report(
    y_test, y_pred,
    labels=np.arange(n_classes),
    target_names=[str(c) for c in label_encoder.classes_],
    zero_division=0,
    digits=4
))


mark_step("Held-out test evaluation", "Completed")



mark_step("Confusion matrix", "Running")
cm = confusion_matrix(y_test, y_pred, labels=np.arange(n_classes))
fig_cm, ax_cm = plt.subplots(
    figsize=(max(7, n_classes * 1.1), max(6, n_classes * 0.9))
)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_,
    ax=ax_cm
)
ax_cm.set_xlabel("Predicted class")
ax_cm.set_ylabel("Actual class")
ax_cm.set_title("Test-set confusion matrix")
fig_cm.tight_layout()
st.pyplot(fig_cm, clear_figure=True)
plt.close(fig_cm)


mark_step("Confusion matrix", "Completed")


# ## 13. Save model, preprocessing objects and experiment outputs
# 
# The saved artifacts are needed for reproducibility. Keep the CSV source, its checksum, the exact label mapping, split seed, library versions and all configuration values with the results.



mark_step("Save model and experiment artifacts", "Running")
OUTPUT_DIR = "ids_experiment_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

model.save(os.path.join(OUTPUT_DIR, "cnn_bilstm_ids.keras"))
joblib.dump(preprocessor, os.path.join(OUTPUT_DIR, "preprocessor.joblib"))
joblib.dump(l1_selector, os.path.join(OUTPUT_DIR, "l1_selector.joblib"))
joblib.dump(label_encoder, os.path.join(OUTPUT_DIR, "label_encoder.joblib"))
np.save(os.path.join(OUTPUT_DIR, "selected_feature_mask.npy"), support_mask)
np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)
np.save(os.path.join(OUTPUT_DIR, "y_pred.npy"), y_pred)
np.save(os.path.join(OUTPUT_DIR, "test_probabilities.npy"), test_probabilities)
pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_).to_csv(
    os.path.join(OUTPUT_DIR, "confusion_matrix.csv")
)
report_df.to_csv(os.path.join(OUTPUT_DIR, "classification_report.csv"))

config = {
    "dataset_file": CSV_PATH,
    "label_column": LABEL_COLUMN,
    "dropped_columns": drop_existing,
    "seed": SEED,
    "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
    "oversampling_enabled": USE_OVERSAMPLING,
    "oversampling_method": OVERSAMPLING_METHOD if USE_OVERSAMPLING else None,
    "selected_feature_count": int(support_mask.sum()),
    "encoded_feature_count": int(len(support_mask)),
    "model": {
        "conv_filters": CONV_FILTERS,
        "kernel_size": KERNEL_SIZE,
        "bilstm_units": BILSTM_UNITS,
        "dropout": DROPOUT_RATE,
        "batch_size": BATCH_SIZE,
        "epochs_requested": EPOCHS,
        "learning_rate": LEARNING_RATE
    },
    "test_metrics": {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1)
    },
    "tensorflow_version": tf.__version__,
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "scikit_learn_version": __import__("sklearn").__version__
}
with open(os.path.join(OUTPUT_DIR, "experiment_config_and_metrics.json"), "w") as f:
    json.dump(config, f, indent=2)

print("Saved artifacts to:", OUTPUT_DIR)


mark_step("Save model and experiment artifacts", "Completed")



# Download a ZIP containing all experiment outputs
import shutil
zip_path = shutil.make_archive("ids_experiment_outputs", "zip", OUTPUT_DIR)
print("ZIP created:", zip_path)

with open(zip_path, "rb") as zip_file:
    zip_bytes = zip_file.read()

st.success("CNN–BiLSTM training and evaluation completed.")
st.download_button(
    label="Download all experiment results (ZIP)",
    data=zip_bytes,
    file_name="ids_experiment_outputs.zip",
    mime="application/zip",
    use_container_width=True
)


# ## 14. Checklist before reporting results in a paper
# 
# - [ ] Record the exact dataset release, download URL/source, file names and SHA-256 hashes.
# - [ ] Confirm the label column and document every attack-to-class mapping.
# - [ ] Confirm whether IDs, IP addresses, timestamps and duplicate records were removed or retained, with reasons.
# - [ ] Use group-disjoint or chronological splitting if records from the same host/session/capture can leak across partitions.
# - [ ] For a temporal BiLSTM claim, build sequences using a documented grouping key, timestamp order, sequence length and stride; do not create sequences across split boundaries.
# - [ ] Fit preprocessing, L1 selection and resampling only on training data (and within each CV fold during tuning).
# - [ ] Report the actual selected feature names, architecture, hyperparameters, random seeds and software versions.
# - [ ] Run multiple seeds and report mean and variability.
# - [ ] Save predictions/probabilities and report per-class precision, recall, F1, support, confusion matrix and macro/weighted averages.
# - [ ] Compare baselines using identical data partitions, preprocessing and tuning budgets.
# 
# ### Scope note
# This notebook trains a CNN–BiLSTM-style model on your uploaded CSV. It does **not** generate the LSORD or CNN+LSTM comparison-table values in the manuscript; those are reported comparison results and require the corresponding source implementation and experimental artifacts to reproduce independently.
