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

st.set_page_config(page_title="IoT IDS CNN–BiLSTM — 5,000 Row Profile", layout="wide")
st.title("IoT Intrusion Detection — RCNN–LSORD-BiLSTM")
st.caption(
    "Resource-conscious profile capped at 5,000 rows. Upload one CSV benchmark at a time. "
    "Training runs only after you press Start."
)

with st.sidebar:
    st.header("Resource controls")
    max_rows = st.selectbox(
        "Maximum rows to use",
        [1000, 2500, 5000],
        index=2,
        format_func=lambda x: f"{x:,} rows"
    )
    epochs = st.slider("Maximum epochs", 3, 20, 3)
    batch_size = st.select_slider("Batch size", options=[32, 64, 128], value=32)
    lstm_units = st.select_slider("BiLSTM units", options=[8, 16, 24], value=8)
    conv_filters = st.select_slider("CNN filters", options=[8, 16, 24], value=8)
    max_features = st.slider("Maximum selected features", 10, 100, 40, step=10)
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

# Persistent visual checklist: completed steps stay visible while later
# stages execute. The current step is highlighted.
pipeline_placeholder = st.empty()
pipeline_steps = [
    "Dataset preparation",
    "Data splitting",
    "Data preprocessing",
    "L1 feature selection",
    "CNN feature extraction",
    "BiLSTM classification",
    "Model training",
    "Performance evaluation",
    "Results and model download",
]

def render_pipeline(current_step, detail=""):
    rows = []
    for index, name in enumerate(pipeline_steps, start=1):
        if index < current_step:
            marker = "✅"
            label = f"**{name}** — Completed"
        elif index == current_step:
            marker = "🔄"
            label = f"**{name}** — In progress"
        else:
            marker = "⏳"
            label = f"{name} — Waiting"
        rows.append(f"- {marker} {index}. {label}")

    content = "### Execution pipeline\n\n" + "\n".join(rows)
    if detail:
        content += f"\n\n**Current activity:** {detail}"
    pipeline_placeholder.markdown(content)


render_pipeline(1, "Waiting to begin")

try:
    # 1. Reduce row count before expensive processing.
    render_pipeline(1, "Cleaning and validating the uploaded CSV")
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
    render_pipeline(2, "Preparing labels and creating train, validation and test sets")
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
    render_pipeline(3, "Imputing missing values, encoding categories and scaling features")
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
    render_pipeline(4, "Selecting the most useful input features with L1 regularization")
    selector_model = LogisticRegression(
        penalty="l1", solver="saga", C=0.5, max_iter=5000, tol=1e-3,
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

    # Show the original and L1-selected feature counts and names.
    try:
        all_feature_names = list(preprocessor.get_feature_names_out())
    except Exception:
        all_feature_names = [f"feature_{i + 1}" for i in range(mask.size)]
    selected_feature_names = [
        str(name) for name, selected in zip(all_feature_names, mask) if selected
    ]
    feature_selection_df = pd.DataFrame({
        "feature": all_feature_names,
        "selected_by_L1": mask.astype(bool)
    })
    st.subheader("L1 feature-selection results")
    fc1, fc2, fc3 = st.columns(3)
    fc1.metric("Original processed features", f"{len(all_feature_names):,}")
    fc2.metric("Selected features", f"{n_features:,}")
    fc3.metric("Features removed", f"{len(all_feature_names) - n_features:,}")
    st.dataframe(
        feature_selection_df[feature_selection_df["selected_by_L1"]].reset_index(drop=True),
        use_container_width=True, height=260
    )
    st.download_button(
        "Download feature-selection report (CSV)",
        data=feature_selection_df.to_csv(index=False),
        file_name="feature_selection_report.csv", mime="text/csv"
    )
    progress.progress(48)

    # 5. Small CNN–BiLSTM model.
    render_pipeline(5, "Creating the CNN feature extractor")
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

    st.subheader("CNN–BiLSTM architecture")
    arch1, arch2 = st.columns(2)
    with arch1:
        st.markdown("**CNN feature extractor**")
        st.write(f"- Input: ({n_features}, 1)")
        st.write(f"- Conv1D filters: {conv_filters}; kernel size: 3")
        st.write("- ReLU activation; same padding")
        st.write("- MaxPooling1D: size 2" if n_features >= 4 else "- Pooling skipped for short feature vector")
    with arch2:
        st.markdown("**BiLSTM classifier**")
        st.write(f"- Bidirectional LSTM: {lstm_units} units per direction")
        st.write("- Dropout: 0.25")
        st.write("- Dense: 32 units, ReLU")
        st.write(f"- Softmax output: {n_classes} classes")
        st.write("- Adam optimizer; sparse categorical cross-entropy")
    with st.expander("View complete Keras model summary"):
        summary_lines = []
        model.summary(print_fn=lambda line: summary_lines.append(line))
        st.code("\n".join(summary_lines), language="text")
    st.metric("Trainable model parameters", f"{model.count_params():,}")
    progress.progress(55)
    render_pipeline(6, "BiLSTM sequence classifier added after the CNN feature extractor")

    # 6. Train with early stopping.
    render_pipeline(7, "Training the CNN–BiLSTM model")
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
    epoch_status = st.empty()
    epoch_progress = st.progress(0)
    epoch_metrics_placeholder = st.empty()

    class LiveEpochProgress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            train_acc = float(logs.get("accuracy", 0.0))
            val_acc = float(logs.get("val_accuracy", 0.0))
            train_loss = float(logs.get("loss", 0.0))
            val_loss = float(logs.get("val_loss", 0.0))
            completed = epoch + 1
            epoch_progress.progress(min(completed / epochs, 1.0))
            epoch_status.info(f"Training epoch {completed}/{epochs} completed")
            m1, m2, m3, m4 = epoch_metrics_placeholder.columns(4)
            m1.metric("Train accuracy", f"{train_acc:.4f}")
            m2.metric("Validation accuracy", f"{val_acc:.4f}")
            m3.metric("Train loss", f"{train_loss:.4f}")
            m4.metric("Validation loss", f"{val_loss:.4f}")


    # Prepare explicit contiguous arrays and feed Keras through tf.data.
    # This bypasses Keras' NumPy/PyDataset adapter, which is where the
    # reported "NoneType copy mode not allowed" exception is occurring.
    X_train_seq = np.ascontiguousarray(
        X_train.reshape((-1, n_features, 1)), dtype=np.float32
    )
    X_val_seq = np.ascontiguousarray(
        X_val.reshape((-1, n_features, 1)), dtype=np.float32
    )
    y_train_array = np.ascontiguousarray(y_train, dtype=np.int32)
    y_val_array = np.ascontiguousarray(y_val, dtype=np.int32)

    if (
        X_train_seq.shape[0] == 0 or X_val_seq.shape[0] == 0
        or y_train_array.ndim != 1 or y_val_array.ndim != 1
        or not np.isfinite(X_train_seq).all()
        or not np.isfinite(X_val_seq).all()
    ):
        raise ValueError(
            "Training/validation arrays are empty or contain invalid values. "
            "Check the CSV, selected label and preprocessing results."
        )

    X_train_tensor = tf.convert_to_tensor(X_train_seq, dtype=tf.float32)
    y_train_tensor = tf.convert_to_tensor(y_train_array, dtype=tf.int32)
    X_val_tensor = tf.convert_to_tensor(X_val_seq, dtype=tf.float32)
    y_val_tensor = tf.convert_to_tensor(y_val_array, dtype=tf.int32)

    # Apply class balancing as per-row sample weights. This works directly
    # with tf.data and avoids relying on the class_weight adapter.
    if use_class_weights:
        class_counts_train = np.bincount(y_train_array, minlength=n_classes)
        class_weight_values = np.zeros(n_classes, dtype=np.float32)
        present = class_counts_train > 0
        class_weight_values[present] = (
            len(y_train_array) /
            (int(present.sum()) * class_counts_train[present])
        )
        sample_weights = class_weight_values[y_train_array]
    else:
        sample_weights = np.ones(len(y_train_array), dtype=np.float32)

    train_ds = tf.data.Dataset.from_tensor_slices(
        (X_train_tensor, y_train_tensor, sample_weights)
    )
    train_ds = train_ds.shuffle(
        buffer_size=min(len(y_train_array), 10000),
        seed=SEED,
        reshuffle_each_iteration=True
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices(
        (X_val_tensor, y_val_tensor)
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=0
    )
    progress.progress(78)

    # 7. Held-out evaluation.
    render_pipeline(8, "Calculating test metrics and generating evaluation plots")
    X_test_seq = np.ascontiguousarray(
        X_test.reshape((-1, n_features, 1)), dtype=np.float32
    )
    X_test_tensor = tf.convert_to_tensor(X_test_seq, dtype=tf.float32)
    test_ds = tf.data.Dataset.from_tensor_slices(X_test_tensor).batch(
        batch_size
    ).prefetch(tf.data.AUTOTUNE)
    probs = model.predict(test_ds, verbose=0)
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

    st.subheader("Evaluation graphs")

    fig_acc, ax_acc = plt.subplots(figsize=(8, 5))
    ax_acc.plot(history.history["accuracy"], marker="o", label="Training accuracy")
    ax_acc.plot(history.history["val_accuracy"], marker="o", label="Validation accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_title("Training and validation accuracy")
    ax_acc.legend()
    ax_acc.grid(alpha=0.25)
    st.pyplot(fig_acc)
    plt.close(fig_acc)

    fig_loss, ax_loss = plt.subplots(figsize=(8, 5))
    ax_loss.plot(history.history["loss"], marker="o", label="Training loss")
    ax_loss.plot(history.history["val_loss"], marker="o", label="Validation loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Training and validation loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.25)
    st.pyplot(fig_loss)
    plt.close(fig_loss)

    # Avoid rendering a massive 835 x 835 matrix; full matrix is downloadable.
    if n_classes <= 30:
        plot_indices = np.arange(n_classes)
        plot_title = "Confusion matrix"
    else:
        support = np.bincount(y_test, minlength=n_classes)
        plot_indices = np.sort(np.argsort(support)[-20:])
        plot_title = "Confusion matrix — 20 most represented test classes"
        st.info("For readability, the graph shows up to 20 classes. The full matrix is downloadable.")
    cm_plot = cm[np.ix_(plot_indices, plot_indices)]
    cm_labels = [str(label_encoder.classes_[i]) for i in plot_indices]
    fig_cm, ax_cm = plt.subplots(figsize=(max(7, min(14, len(plot_indices) * 0.55)),
                                          max(6, min(12, len(plot_indices) * 0.5))))
    im = ax_cm.imshow(cm_plot, interpolation="nearest", aspect="auto")
    ax_cm.set_title(plot_title)
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    ax_cm.set_xticks(np.arange(len(plot_indices)), labels=cm_labels, rotation=60, ha="right")
    ax_cm.set_yticks(np.arange(len(plot_indices)), labels=cm_labels)
    fig_cm.colorbar(im, ax=ax_cm)
    fig_cm.tight_layout()
    st.pyplot(fig_cm)
    plt.close(fig_cm)

    st.download_button(
        "Download classification report (CSV)",
        data=report_df.to_csv().encode("utf-8"),
        file_name="classification_report.csv", mime="text/csv"
    )
    cm_csv = pd.DataFrame(cm, index=label_encoder.classes_,
                          columns=label_encoder.classes_).to_csv().encode("utf-8")
    st.download_button(
        "Download full confusion matrix (CSV)",
        data=cm_csv, file_name="confusion_matrix.csv", mime="text/csv"
    )


    # 8. Save compact experiment outputs. Do not store the uploaded dataset.
    render_pipeline(9, "Saving the trained model and experiment reports")
    model.save(os.path.join(OUTPUT_DIR, "cnn_bilstm_ids.keras"))
    import joblib
    joblib.dump(preprocessor, os.path.join(OUTPUT_DIR, "preprocessor.joblib"), compress=3)
    joblib.dump(selector, os.path.join(OUTPUT_DIR, "l1_selector.joblib"), compress=3)
    joblib.dump(label_encoder, os.path.join(OUTPUT_DIR, "label_encoder.joblib"), compress=3)
    np.save(os.path.join(OUTPUT_DIR, "selected_feature_mask.npy"), mask)
    feature_selection_df.to_csv(
        os.path.join(OUTPUT_DIR, "feature_selection_report.csv"), index=False
    )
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
        "model_parameters": int(model.count_params()),
        "selected_features": selected_feature_names,
        "metrics": {
            "accuracy": float(accuracy), "macro_precision": float(macro_p),
            "macro_recall": float(macro_r), "macro_f1": float(macro_f1),
            "weighted_precision": float(weighted_p),
            "weighted_recall": float(weighted_r), "weighted_f1": float(weighted_f1)
        }
    }
    with open(os.path.join(OUTPUT_DIR, "experiment_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    architecture_lines = []
    model.summary(print_fn=lambda line: architecture_lines.append(line))
    with open(os.path.join(OUTPUT_DIR, "model_architecture.txt"), "w") as f:
        f.write("\n".join(architecture_lines))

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
    render_pipeline(10, "All stages completed successfully")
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
        "If training fails again, open Manage app → Logs and share the complete "
        "traceback. For memory errors, reduce the maximum row count and batch size. "
        "For label/split errors, verify that the selected target is the attack-label column."
    )
