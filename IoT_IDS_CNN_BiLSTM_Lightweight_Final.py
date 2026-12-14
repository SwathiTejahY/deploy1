#!/usr/bin/env python
# Lightweight IoT Intrusion Detection: CNN–BiLSTM
# Designed for Streamlit Community Cloud with limited CPU/RAM.

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYTHONHASHSEED", "42")

import io
import json
import zipfile
import random
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support
)

# Define output location before any code can use it.
OUTPUT_DIR = "ids_experiment_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

st.set_page_config(page_title="Lightweight IoT IDS", layout="wide")
st.title("IoT Intrusion Detection — Lightweight CNN–BiLSTM")
st.caption(
    "A resource-conscious implementation. Upload one CSV benchmark at a time. "
    "Training runs only after you press Start."
)

with st.sidebar:
    st.header("Resource controls")
    max_rows = st.selectbox(
        "Maximum rows to use",
        [10000, 25000, 50000, 100000, 0],
        index=2,
        format_func=lambda x: "All rows (may exceed free limits)" if x == 0 else f"{x:,} rows"
    )
    epochs = st.slider("Maximum epochs", 3, 20, 8)
    batch_size = st.select_slider("Batch size", options=[32, 64, 128, 256], value=128)
    lstm_units = st.select_slider("BiLSTM units", options=[8, 16, 24, 32], value=16)
    conv_filters = st.select_slider("CNN filters", options=[8, 16, 24, 32], value=16)
    max_features = st.slider("Maximum selected features", 10, 200, 80, step=10)
    use_class_weights = st.checkbox("Compensate for class imbalance", value=True)

uploaded = st.file_uploader("Upload dataset CSV", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV file to see its columns and begin.")
    st.stop()

try:
    df = pd.read_csv(uploaded, low_memory=False)
    df.columns = df.columns.astype(str).str.strip()
except Exception as exc:
    st.error(f"Could not read this CSV: {exc}")
    st.stop()

if df.empty:
    st.error("The uploaded CSV has no rows.")
    st.stop()

st.write(f"**Dataset:** {uploaded.name}  |  **Original shape:** {df.shape[0]:,} rows × {df.shape[1]} columns")
st.dataframe(df.head(8), use_container_width=True)

label_column = st.selectbox(
    "Select the target / label column",
    options=list(df.columns),
    index=(list(df.columns).index("Label") if "Label" in df.columns else len(df.columns) - 1)
)
drop_columns = st.multiselect(
    "Optional identifier columns to exclude",
    options=[c for c in df.columns if c != label_column],
    help="Exclude flow IDs, IP addresses, timestamps, or row identifiers when they should not be model inputs."
)

if not st.button("Start training and evaluation", type="primary", use_container_width=True):
    st.info("Choose the target column and press Start training and evaluation.")
    st.stop()

progress = st.progress(0)
status = st.empty()

try:
    # 1. Reduce row count before expensive processing.
    status.info("1/8 — Preparing dataset")
    df = df.drop_duplicates()
    df = df.dropna(subset=[label_column]).copy()
    if max_rows and len(df) > max_rows:
        # Stratified sampling keeps class proportions more representative.
        try:
            _, df = train_test_split(
                df, test_size=max_rows, random_state=SEED, stratify=df[label_column].astype(str)
            )
        except ValueError:
            df = df.sample(n=max_rows, random_state=SEED)
    df[label_column] = df[label_column].astype(str).str.strip()
    progress.progress(10)

    X_df = df.drop(columns=[label_column] + drop_columns, errors="ignore").copy()
    y_text = df[label_column].copy()

    # Remove unusable columns and normalize infinities.
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    X_df = X_df.dropna(axis=1, how="all")
    X_df = X_df.loc[:, X_df.nunique(dropna=True) > 1]
    if X_df.shape[1] == 0:
        raise ValueError("No usable feature columns remain after excluding identifiers and empty/constant columns.")

    # Keep categorical expansion bounded to reduce RAM use.
    numeric_cols = X_df.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X_df.columns if c not in numeric_cols]

    # Check that the selected target looks like an attack-label column.
    # Very high-cardinality numeric targets are commonly accidental selections
    # such as Flow Duration, timestamps, ports, or identifiers.
    numeric_target = pd.to_numeric(y_text, errors="coerce")
    numeric_ratio = float(numeric_target.notna().mean())
    if y_text.nunique() > 50 and numeric_ratio > 0.95:
        raise ValueError(
            f"The selected target column '{label_column}' has {y_text.nunique():,} "
            "unique values and is almost entirely numeric. This is likely a "
            "feature/identifier (for example Flow Duration), not the attack label. "
            "Choose the dataset's Label or Attack column, then run again."
        )

    # 2. Remove extremely rare labels, re-encode, and create a robust
    # per-class 70/15/15 split. For this split, each retained class needs
    # at least 7 rows so train, validation, and test each receive examples.
    status.info("2/8 — Preparing labels and splitting train/validation/test data")
    original_encoder = LabelEncoder()
    y_initial = original_encoder.fit_transform(y_text)
    class_counts = pd.Series(y_initial).value_counts().sort_index()
    minimum_per_class = 7
    retained_codes = class_counts[class_counts >= minimum_per_class].index.to_numpy()

    keep = np.isin(y_initial, retained_codes)
    excluded_labels = [
        str(original_encoder.classes_[code])
        for code in class_counts.index
        if code not in set(retained_codes.tolist())
    ]

    X_df = X_df.loc[keep].reset_index(drop=True)
    y_text = y_text.loc[keep].reset_index(drop=True)

    if y_text.nunique() < 2:
        raise ValueError(
            "After excluding classes with fewer than 7 rows, fewer than two "
            "classes remain. Upload more examples per class. For a quick "
            "pipeline test, use a larger sample with at least 7 rows per label."
        )

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_text)
    n_classes = len(label_encoder.classes_)

    # Split each class separately to guarantee that every retained class
    # appears in all three partitions, even when class counts are uneven.
    rng = np.random.default_rng(SEED)
    train_indices, val_indices, test_indices = [], [], []
    for class_id in range(n_classes):
        class_indices = np.flatnonzero(y == class_id)
        rng.shuffle(class_indices)
        n = len(class_indices)

        n_test = max(1, int(round(n * 0.15)))
        n_val = max(1, int(round(n * 0.15)))
        # Preserve at least one training example.
        while n_test + n_val >= n:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        n_train = n - n_val - n_test
        if n_train < 1:
            raise ValueError(
                f"Cannot split class '{label_encoder.classes_[class_id]}' "
                "into train, validation and test sets."
            )

        train_indices.extend(class_indices[:n_train].tolist())
        val_indices.extend(class_indices[n_train:n_train + n_val].tolist())
        test_indices.extend(class_indices[n_train + n_val:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    X_train_df = X_df.iloc[train_indices].reset_index(drop=True)
    X_val_df = X_df.iloc[val_indices].reset_index(drop=True)
    X_test_df = X_df.iloc[test_indices].reset_index(drop=True)
    y_train = y[train_indices]
    y_val = y[val_indices]
    y_test = y[test_indices]

    if excluded_labels:
        # Do not render thousands of labels in the app: that can make the page
        # appear frozen. Show a short sample and provide the full list as CSV.
        st.warning(
            f"Excluded {len(excluded_labels):,} rare classes with fewer than "
            f"{minimum_per_class} rows. They are not represented in the test metrics. "
            "Only the first 15 excluded labels are shown below."
        )
        st.caption("Sample excluded labels: " + ", ".join(excluded_labels[:15]))
        excluded_csv = pd.DataFrame({"excluded_label": excluded_labels}).to_csv(index=False)
        st.download_button(
            "Download excluded class labels (CSV)",
            data=excluded_csv,
            file_name="excluded_class_labels.csv",
            mime="text/csv"
        )

    st.write(
        f"Retained **{len(y):,} rows** across **{n_classes} classes**. "
        f"Split: {len(y_train):,} train / {len(y_val):,} validation / {len(y_test):,} test."
    )
    progress.progress(20)

    # 3. Fit preprocessing on training data only.
    status.info("3/8 — Preprocessing training data")
    transformers = []
    if numeric_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ])
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        try:
            encoder = OneHotEncoder(
                handle_unknown="ignore", sparse_output=False, max_categories=20
            )
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", encoder)
        ])
        transformers.append(("cat", cat_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    X_train = np.asarray(preprocessor.fit_transform(X_train_df), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(X_val_df), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(X_test_df), dtype=np.float32)
    progress.progress(35)

    # 4. Compact L1 feature selection.
    status.info("4/8 — Selecting features with L1 regularization")
    selector_model = LogisticRegression(
        penalty="l1", solver="saga", C=0.5, max_iter=400,
        class_weight="balanced" if use_class_weights else None,
        random_state=SEED, n_jobs=1
    )
    selector = SelectFromModel(selector_model, threshold="mean", max_features=max_features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        selector.fit(X_train, y_train)
    mask = selector.get_support()
    if not mask.any():
        mask[:min(max_features, X_train.shape[1])] = True
    X_train = X_train[:, mask]
    X_val = X_val[:, mask]
    X_test = X_test[:, mask]
    n_features = X_train.shape[1]
    if n_features < 2:
        raise ValueError("Feature selection retained fewer than 2 features; increase the feature limit.")
    progress.progress(48)

    # 5. Small CNN–BiLSTM model.
    status.info("5/8 — Building compact CNN–BiLSTM model")
    n_classes = len(label_encoder.classes_)
    inputs = tf.keras.Input(shape=(n_features, 1))
    x = tf.keras.layers.Conv1D(conv_filters, 3, padding="same", activation="relu")(inputs)
    if n_features >= 4:
        x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(lstm_units, return_sequences=False)
    )(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    progress.progress(55)

    # 6. Train with early stopping.
    status.info("6/8 — Training model")
    class_weight = None
    if use_class_weights:
        total = len(y_train)
        class_weight = {
            int(c): float(total / (n_classes * count))
            for c, count in enumerate(np.bincount(y_train))
            if count > 0
        }

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=2, factor=0.5, min_lr=1e-6
        )
    ]
    history = model.fit(
        X_train.reshape((-1, n_features, 1)), y_train,
        validation_data=(X_val.reshape((-1, n_features, 1)), y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=0
    )
    progress.progress(78)

    # 7. Held-out evaluation.
    status.info("7/8 — Evaluating on held-out test data")
    probs = model.predict(
        X_test.reshape((-1, n_features, 1)), batch_size=batch_size, verbose=0
    )
    pred = np.argmax(probs, axis=1)
    accuracy = accuracy_score(y_test, pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, pred, average="weighted", zero_division=0
    )
    report = classification_report(
        y_test, pred, labels=np.arange(n_classes),
        target_names=[str(v) for v in label_encoder.classes_],
        zero_division=0, output_dict=True
    )
    report_df = pd.DataFrame(report).transpose()
    cm = confusion_matrix(y_test, pred, labels=np.arange(n_classes))
    progress.progress(90)

    st.subheader("Held-out test results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{accuracy:.4f}")
    c2.metric("Macro F1", f"{macro_f1:.4f}")
    c3.metric("Weighted F1", f"{weighted_f1:.4f}")
    c4.metric("Macro recall", f"{macro_r:.4f}")
    st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history["accuracy"], label="Train accuracy")
    ax.plot(history.history["val_accuracy"], label="Validation accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training history")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    fig_cm, ax_cm = plt.subplots(figsize=(7, 6))
    im = ax_cm.imshow(cm, interpolation="nearest")
    ax_cm.set_title("Confusion matrix")
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    ax_cm.set_xticks(np.arange(n_classes), labels=label_encoder.classes_, rotation=45, ha="right")
    ax_cm.set_yticks(np.arange(n_classes), labels=label_encoder.classes_)
    fig_cm.colorbar(im, ax=ax_cm)
    fig_cm.tight_layout()
    st.pyplot(fig_cm)
    plt.close(fig_cm)

    # 8. Save compact experiment outputs. Do not store the uploaded dataset.
    status.info("8/8 — Saving results")
    model.save(os.path.join(OUTPUT_DIR, "cnn_bilstm_ids.keras"))
    import joblib
    joblib.dump(preprocessor, os.path.join(OUTPUT_DIR, "preprocessor.joblib"), compress=3)
    joblib.dump(selector, os.path.join(OUTPUT_DIR, "l1_selector.joblib"), compress=3)
    joblib.dump(label_encoder, os.path.join(OUTPUT_DIR, "label_encoder.joblib"), compress=3)
    np.save(os.path.join(OUTPUT_DIR, "selected_feature_mask.npy"), mask)
    report_df.to_csv(os.path.join(OUTPUT_DIR, "classification_report.csv"))
    pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_).to_csv(
        os.path.join(OUTPUT_DIR, "confusion_matrix.csv")
    )
    pd.DataFrame({"actual": y_test, "predicted": pred}).to_csv(
        os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False
    )
    config = {
        "created_utc": datetime.utcnow().isoformat(),
        "dataset_name": uploaded.name,
        "rows_used": int(len(df)),
        "features_before_selection": int(mask.size),
        "features_after_selection": int(mask.sum()),
        "classes": [str(v) for v in label_encoder.classes_],
        "split": "70/15/15 stratified",
        "epochs_requested": int(epochs),
        "epochs_completed": int(len(history.history["loss"])),
        "batch_size": int(batch_size),
        "cnn_filters": int(conv_filters),
        "bilstm_units": int(lstm_units),
        "metrics": {
            "accuracy": float(accuracy), "macro_precision": float(macro_p),
            "macro_recall": float(macro_r), "macro_f1": float(macro_f1),
            "weighted_precision": float(weighted_p),
            "weighted_recall": float(weighted_r), "weighted_f1": float(weighted_f1)
        }
    }
    with open(os.path.join(OUTPUT_DIR, "experiment_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for filename in os.listdir(OUTPUT_DIR):
            path = os.path.join(OUTPUT_DIR, filename)
            if os.path.isfile(path):
                zf.write(path, arcname=filename)
    zip_buffer.seek(0)
    st.download_button(
        "Download experiment results (ZIP)",
        data=zip_buffer.getvalue(),
        file_name="iot_ids_results.zip",
        mime="application/zip",
        use_container_width=True
    )
    progress.progress(100)
    status.success("Training and evaluation completed.")
    st.caption(
        "Research note: this compact version uses selected tabular features as the CNN–BiLSTM sequence. "
        "It does not establish real temporal learning unless records are grouped and ordered into genuine sequences."
    )

except Exception as exc:
    progress.empty()
    status.error(f"Execution stopped: {type(exc).__name__}: {exc}")
    st.exception(exc)
    st.info(
        "If this is a rare-class split issue, inspect class counts. "
        "If memory is exhausted, select a smaller maximum row count and retry."
    )
