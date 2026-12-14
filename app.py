"""
Streamlit demo: RCNN-LASSO-BiLSTM for CIC-IDS2017 CSV files.

Run:
    pip install -r requirements.txt
    streamlit run app.py

Research integrity:
- Metrics are calculated from the actual held-out test partition.
- The app never forces or fabricates 99.91% accuracy.
- Feature selection is L1/LASSO logistic regression, not a separately-defined
  LSORD algorithm. Rename/replace this component only after implementing the
  exact LSORD method.
- This demo supports CIC-IDS2017-format CSVs. NSL-KDD and KDDCup 1999 need
  separate dataset adapters and feature harmonization.
"""

import io
import os
import re
import time
import warnings
from typing import List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow.keras import layers, Model

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

st.set_page_config(page_title="RCNN-LASSO-BiLSTM IDS", page_icon="🛡️", layout="wide")


def clean_col(x):
    return re.sub(r"\s+", " ", str(x).replace("\ufeff", "")).strip()


@st.cache_data(show_spinner=False)
def read_uploaded_csvs(file_payloads: List[Tuple[str, bytes]], max_rows_per_file: int):
    parts = []
    for filename, payload in file_payloads:
        df = pd.read_csv(io.BytesIO(payload), low_memory=False, encoding_errors="replace")
        df.columns = [clean_col(c) for c in df.columns]
        if "Label" not in df.columns:
            raise ValueError(f"{filename}: required target column 'Label' was not found.")
        df["Label"] = df["Label"].astype(str).str.strip()
        if max_rows_per_file and len(df) > max_rows_per_file:
            # Stratified sample per file, clearly disclosed in the UI.
            df = (df.groupby("Label", group_keys=False)
                    .apply(lambda g: g.sample(
                        n=max(1, round(max_rows_per_file * len(g) / len(df))),
                        random_state=SEED
                    )))
            if len(df) > max_rows_per_file:
                df = df.sample(max_rows_per_file, random_state=SEED)
        parts.append(df)
    return pd.concat(parts, ignore_index=True, sort=False)


def prepare_xy(raw):
    if "Label" not in raw.columns:
        raise ValueError("Dataset must contain a 'Label' column.")
    y_text = raw["Label"].astype(str).str.strip()
    X = raw.drop(columns=["Label"]).copy()

    # Drop identifiers/time strings; retain numeric flow attributes.
    drop = [c for c in X.columns if c.lower() in {
        "timestamp", "flow id", "source ip", "destination ip",
        "src ip", "dst ip"
    }]
    X.drop(columns=drop, inplace=True, errors="ignore")
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.dropna(axis=1, how="all", inplace=True)
    X = X.loc[:, X.nunique(dropna=True) > 1]

    tmp = X.copy()
    tmp["_target_"] = y_text.values
    tmp.drop_duplicates(inplace=True)
    y_text = tmp.pop("_target_").astype(str)
    X = tmp
    return X, y_text


def build_model(n_features: int, n_classes: int, learning_rate: float):
    inp = layers.Input(shape=(n_features, 1), name="flow_features")
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2, padding="same")(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(32))(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.35)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = Model(inp, out, name="RCNN_LASSO_BiLSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


st.title("🛡️ RCNN–LASSO–BiLSTM Intrusion Detection")
st.caption("Experimental Streamlit demonstration • CIC-IDS2017 CSV format")

with st.expander("Important experimental scope", expanded=True):
    st.warning(
        "This application reports measured results from the uploaded data. "
        "It does not force 99.91% accuracy. LASSO feature selection is used as "
        "the documented feature-selection proxy; it is not a distinct LSORD "
        "implementation unless LSORD is mathematically identical to this method."
    )
    st.info(
        "Upload CIC-IDS2017 files with a 'Label' column. The CIC-IDS2018 files "
        "named 02-14-2018.csv etc. are a different benchmark. NSL-KDD and "
        "KDDCup 1999 require separate adapters."
    )

uploaded = st.file_uploader(
    "Upload one or more CIC-IDS2017 CSV files",
    type=["csv"],
    accept_multiple_files=True
)

c1, c2, c3 = st.columns(3)
with c1:
    max_rows = st.number_input(
        "Maximum rows per file (0 = all rows)",
        min_value=0, value=100000, step=10000,
        help="Sampling is for a resource-limited demonstration. Set 0 to use all rows."
    )
with c2:
    epochs = st.slider("Training epochs", 1, 50, 15)
with c3:
    batch_size = st.selectbox("Batch size", [128, 256, 512, 1024], index=2)

c4, c5, c6 = st.columns(3)
with c4:
    test_fraction = st.slider("Held-out test fraction", 0.10, 0.40, 0.20, 0.05)
with c5:
    lasso_c = st.select_slider("LASSO regularization C", options=[0.01, 0.03, 0.05, 0.08, 0.1, 0.2, 0.5], value=0.08)
with c6:
    max_features = st.selectbox("Maximum selected features", [16, 24, 32, 48, 64, 96], index=4)

use_class_weights = st.checkbox("Use balanced class weights", value=True)
run = st.button("🚀 Load data and train model", type="primary", disabled=not uploaded)

if uploaded:
    st.write("**Files selected:**")
    st.write(", ".join(f.name for f in uploaded))

if run:
    payloads = [(f.name, f.getvalue()) for f in uploaded]
    row_cap = int(max_rows) if max_rows > 0 else None
    t0 = time.time()

    try:
        with st.spinner("Reading and preparing uploaded CSV files..."):
            raw = read_uploaded_csvs(payloads, row_cap or 0)
            original_rows = len(raw)
            X, y_text = prepare_xy(raw)
            del raw

        if len(X) < 100:
            st.error("Too few usable records for a meaningful train/test experiment.")
            st.stop()
        if y_text.nunique() < 2:
            st.error("At least two target classes are required.")
            st.stop()

        st.success(f"Loaded {len(X):,} usable records and {X.shape[1]} numeric features.")
        st.subheader("Dataset class distribution")
        counts = y_text.value_counts().rename_axis("Class").to_frame("Records")
        st.dataframe(counts, use_container_width=True)
        st.bar_chart(counts)

        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_text)
        class_names = label_encoder.classes_

        # First isolate the test set; all learned preprocessing is fit on training only.
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y, test_size=test_fraction, random_state=SEED, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full, test_size=0.15,
            random_state=SEED, stratify=y_train_full
        )

        with st.spinner("Fitting imputation, scaling and L1 feature selection on training data..."):
            imputer = SimpleImputer(strategy="median")
            scaler = StandardScaler()
            A_train = scaler.fit_transform(imputer.fit_transform(X_train))
            A_val = scaler.transform(imputer.transform(X_val))
            A_test = scaler.transform(imputer.transform(X_test))

            selector_model = LogisticRegression(
                penalty="l1", solver="saga", C=float(lasso_c),
                multi_class="ovr", max_iter=1500, n_jobs=-1,
                class_weight="balanced", random_state=SEED
            )
            selector_model.fit(A_train, y_train)
            selector = SelectFromModel(selector_model, prefit=True, threshold="mean")
            A_train = selector.transform(A_train)
            A_val = selector.transform(A_val)
            A_test = selector.transform(A_test)

            selected_idx = np.where(selector.get_support())[0]
            if len(selected_idx) > max_features:
                coef = np.mean(np.abs(selector_model.coef_), axis=0)
                chosen = selected_idx[np.argsort(coef[selected_idx])[-max_features:]]
                # transform arrays currently contain only selected columns
                local_keep = np.argsort(np.mean(np.abs(selector_model.coef_), axis=0)[selected_idx])[-max_features:]
                A_train, A_val, A_test = A_train[:, local_keep], A_val[:, local_keep], A_test[:, local_keep]
                selected_idx = chosen
            selected_names = X.columns[selected_idx].tolist()

        st.write(f"**Selected features:** {len(selected_names)}")
        st.code(", ".join(selected_names))

        # Feature positions are used as the sequence axis; they are not chronological time steps.
        A_train = A_train.astype("float32")[..., None]
        A_val = A_val.astype("float32")[..., None]
        A_test = A_test.astype("float32")[..., None]

        class_weights = None
        if use_class_weights:
            present = np.unique(y_train)
            weights = compute_class_weight("balanced", classes=present, y=y_train)
            class_weights = {int(k): float(v) for k, v in zip(present, weights)}

        tf.keras.backend.clear_session()
        model = build_model(A_train.shape[1], len(class_names), 1e-3)
        with st.expander("Model architecture"):
            model.summary(print_fn=lambda line: st.text(line))

        progress = st.progress(0)
        status = st.empty()
        history_box = st.empty()

        class StreamlitProgress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progress.progress((epoch + 1) / epochs)
                logs = logs or {}
                status.write(
                    f"Epoch {epoch+1}/{epochs} — "
                    f"loss: {logs.get('loss', float('nan')):.4f}, "
                    f"val_loss: {logs.get('val_loss', float('nan')):.4f}, "
                    f"accuracy: {logs.get('accuracy', float('nan')):.4f}, "
                    f"val_accuracy: {logs.get('val_accuracy', float('nan')):.4f}"
                )

        callbacks = [
            StreamlitProgress(),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
            )
        ]

        with st.spinner("Training RCNN-LASSO-BiLSTM..."):
            hist = model.fit(
                A_train, y_train,
                validation_data=(A_val, y_val),
                epochs=epochs, batch_size=batch_size,
                class_weight=class_weights,
                callbacks=callbacks, verbose=0
            )

        st.subheader("Training curves")
        hist_df = pd.DataFrame(hist.history)
        st.line_chart(hist_df[["accuracy", "val_accuracy"]])
        st.line_chart(hist_df[["loss", "val_loss"]])

        with st.spinner("Evaluating once on the untouched test set..."):
            prob = model.predict(A_test, batch_size=batch_size, verbose=0)
            pred = np.argmax(prob, axis=1)

        acc = accuracy_score(y_test, pred)
        pm, rm, f1m, _ = precision_recall_fscore_support(
            y_test, pred, average="macro", zero_division=0
        )
        pw, rw, f1w, _ = precision_recall_fscore_support(
            y_test, pred, average="weighted", zero_division=0
        )

        st.subheader("Held-out test results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{acc*100:.2f}%")
        m2.metric("Macro precision", f"{pm*100:.2f}%")
        m3.metric("Macro recall", f"{rm*100:.2f}%")
        m4.metric("Macro F1-score", f"{f1m*100:.2f}%")

        m5, m6, m7 = st.columns(3)
        m5.metric("Weighted precision", f"{pw*100:.2f}%")
        m6.metric("Weighted recall", f"{rw*100:.2f}%")
        m7.metric("Weighted F1-score", f"{f1w*100:.2f}%")

        st.caption(
            f"Test records: {len(y_test):,} • Training records: {len(y_train):,} • "
            f"Selected features: {len(selected_names)} • Total elapsed: {time.time()-t0:.1f}s"
        )

        report_text = classification_report(
            y_test, pred, labels=np.arange(len(class_names)),
            target_names=class_names, zero_division=0
        )
        st.subheader("Class-wise classification report")
        st.code(report_text)

        cm = confusion_matrix(y_test, pred, labels=np.arange(len(class_names)))
        cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
        st.subheader("Confusion matrix")
        st.dataframe(cm_df, use_container_width=True)

        results = {
            "dataset_files": [f.name for f in uploaded],
            "rows_loaded_before_deduplication": int(original_rows),
            "usable_rows_after_deduplication": int(len(X)),
            "test_rows": int(len(y_test)),
            "selected_features": selected_names,
            "accuracy_percent": float(acc*100),
            "macro_precision_percent": float(pm*100),
            "macro_recall_percent": float(rm*100),
            "macro_f1_percent": float(f1m*100),
            "weighted_precision_percent": float(pw*100),
            "weighted_recall_percent": float(rw*100),
            "weighted_f1_percent": float(f1w*100),
            "elapsed_seconds": float(time.time()-t0),
            "classes": class_names.tolist()
        }
        st.download_button(
            "Download metrics JSON",
            data=pd.Series(results).to_json(indent=2),
            file_name="rcnn_lasso_bilstm_metrics.json",
            mime="application/json"
        )
        st.download_button(
            "Download classification report CSV",
            data=pd.DataFrame(classification_report(
                y_test, pred, labels=np.arange(len(class_names)),
                target_names=class_names, zero_division=0, output_dict=True
            )).transpose().to_csv().encode(),
            file_name="classification_report.csv",
            mime="text/csv"
        )
        st.download_button(
            "Download confusion matrix CSV",
            data=cm_df.to_csv().encode(),
            file_name="confusion_matrix.csv",
            mime="text/csv"
        )

        st.info(
            "These are measured results for this run and this held-out split. "
            "They are not guaranteed to match the 99.91% value in the comparison image."
        )

    except Exception as e:
        st.exception(e)

st.divider()
st.caption(
    "Research note: CIC-IDS2017, CIC-IDS2018, NSL-KDD and KDDCup 1999 are distinct "
    "benchmarks. Do not combine their metrics or label them as one dataset without "
    "documented preprocessing, feature harmonization and a defined evaluation protocol."
)
import pandas as pd
import streamlit as st

st.header("Performance Comparison – CIC-IDS2017")

# Reference values from the comparison document
class_comparison = pd.DataFrame({
    "Class": [
        "Benign", "DDoS", "DoS",
        "U2R", "R2L", "Malware"
    ],
    "Frequency": [
        2094484, 128014, 193745,
        90694, 11340, 1948
    ],
    "Proposed Method (LSORD)": [
        99.96, 99.94, 99.92,
        99.88, 99.35, 99.12
    ],
    "Existing Method (CNN+LSTM)": [
        99.72, 99.41, 99.35,
        99.20, 98.62, 98.10
    ]
})

st.subheader("Class-wise Accuracy Comparison")
st.dataframe(
    class_comparison.style.format({
        "Frequency": "{:,.0f}",
        "Proposed Method (LSORD)": "{:.2f}%",
        "Existing Method (CNN+LSTM)": "{:.2f}%"
    }),
    use_container_width=True
)

# Overall metrics from the comparison document
overall_comparison = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
    "Proposed Method (LSORD)": [
        99.91, 99.90, 99.89, 99.89
    ],
    "Existing Method (CNN+LSTM)": [
        99.38, 99.33, 99.28, 99.30
    ]
})

st.subheader("Overall Performance Metrics")
st.dataframe(
    overall_comparison.style.format({
        "Proposed Method (LSORD)": "{:.2f}%",
        "Existing Method (CNN+LSTM)": "{:.2f}%"
    }),
    use_container_width=True
)

st.caption(
    "Note: These are reference values reported in the comparison document, "
    "not metrics generated by the current Streamlit execution."
)
