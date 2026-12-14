print("\\nClassification report:")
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
plt.figure(figsize=(max(7, n_classes * 1.1), max(6, n_classes * 0.9)))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.title("Test-set confusion matrix")
plt.tight_layout()
st.pyplot(plt.gcf(), clear_figure=True)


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
    "pandas_version": pd.__version__
}
with open(os.path.join(OUTPUT_DIR, "experiment_config_and_metrics.json"), "w") as f:
    json.dump(config, f, indent=2)

print("Saved artifacts to:", OUTPUT_DIR)


mark_step("Save model and experiment artifacts", "Completed")



# Download a ZIP containing all experiment outputs
import shutil
zip_path = shutil.make_archive("ids_experiment_outputs", "zip", OUTPUT_DIR)
print("ZIP created:", zip_path)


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
