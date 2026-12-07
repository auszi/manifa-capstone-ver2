import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

FEATURE_COLS = [
    "cpu_utilization",
    "memory_usage",
    "db_connection_pool_usage",
    "network_throughput_mbps",
    "application_error_rate",
    "neft_success_rate",
    "imps_success_rate",
    "rtgs_success_rate",
    "avg_transaction_processing_time_ms",
    "auth_success_rate",
    "transaction_volume_per_hour",
    "service_uptime",
]


def derive_criticality_labels(df: pd.DataFrame) -> pd.Series:
    """Derive 3-tier system criticality (Normal, Warning, Critical) from SLA & resource thresholds."""
    critical_mask = (
        (df["service_uptime"] < 99.0)
        | (df["application_error_rate"] >= 5.0)
        | (df["neft_success_rate"] < 95.0)
        | (df["imps_success_rate"] < 95.0)
        | (df["rtgs_success_rate"] < 95.0)
        | (df["auth_success_rate"] < 95.0)
        | (df["cpu_utilization"] >= 90.0)
        | (df["db_connection_pool_usage"] >= 90.0)
    )

    warning_mask = ~critical_mask & (
        (df["service_uptime"] < 99.8)
        | (df["application_error_rate"] >= 2.0)
        | (df["neft_success_rate"] < 98.0)
        | (df["imps_success_rate"] < 98.5)
        | (df["rtgs_success_rate"] < 99.0)
        | (df["auth_success_rate"] < 99.0)
        | (df["cpu_utilization"] >= 75.0)
        | (df["memory_usage"] >= 80.0)
        | (df["db_connection_pool_usage"] >= 75.0)
        | (df["avg_transaction_processing_time_ms"] >= 300.0)
    )

    labels = np.where(
        critical_mask,
        "Critical",
        np.where(warning_mask, "Warning", "Normal"),
    )
    return pd.Series(labels, index=df.index, name="criticality")


def build_dense_nn(input_dim: int, num_classes: int) -> keras.Model:
    """Build a 2D-input Dense Neural Network for multi-class criticality classification."""
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.25),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.20),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    project_root = Path(__file__).resolve().parent
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    infra_path = processed_dir / "processed_infra.csv"
    if not infra_path.exists():
        raise FileNotFoundError(
            f"Missing {infra_path}. Run 'py data_preprocessing.py' first."
        )

    print("1. Loading processed infrastructure telemetry...")
    infra_df = pd.read_csv(infra_path)
    if "timestamp_min" in infra_df.columns:
        infra_df["timestamp_min"] = pd.to_datetime(infra_df["timestamp_min"])
        infra_df = infra_df.sort_values("timestamp_min").reset_index(drop=True)

    available_features = [c for c in FEATURE_COLS if c in infra_df.columns]
    y_labels = derive_criticality_labels(infra_df)

    print("\n   Derived Criticality Class Distribution:")
    for cls_name, count in y_labels.value_counts().items():
        print(f"     {cls_name:<10}: {count:5d} ({count / len(y_labels) * 100:5.2f}%)")

    # 2. Chronological 80/20 Train/Test Split (zero data leakage)
    split_idx = int(len(infra_df) * 0.8)
    X_train_raw = infra_df.iloc[:split_idx][available_features].to_numpy(
        dtype=np.float32
    )
    X_test_raw = infra_df.iloc[split_idx:][available_features].to_numpy(
        dtype=np.float32
    )
    y_train_raw = y_labels.iloc[:split_idx]
    y_test_raw = y_labels.iloc[split_idx:]

    # 3. Fit Imputer, StandardScaler, and LabelEncoder strictly on Training Set
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    label_encoder = LabelEncoder()

    X_train_2d = scaler.fit_transform(imputer.fit_transform(X_train_raw)).astype(
        np.float32
    )
    X_test_2d = scaler.transform(imputer.transform(X_test_raw)).astype(
        np.float32
    )

    y_train = label_encoder.fit_transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)
    class_names = list(label_encoder.classes_)
    num_classes = len(class_names)

    # Compute balanced class weights so minority Critical/Warning spikes aren't ignored
    weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weight_dict = {i: float(w) for i, w in enumerate(weights)}

    print(
        f"\n2. Training Keras Dense NN on 2D numerical array {X_train_2d.shape} ({num_classes} classes: {class_names})..."
    )
    model = build_dense_nn(
        input_dim=X_train_2d.shape[1], num_classes=num_classes
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )

    model.fit(
        X_train_2d,
        y_train,
        validation_split=0.15,
        epochs=60,
        batch_size=32,
        class_weight=class_weight_dict,
        callbacks=[early_stop],
        verbose=1,
    )

    # 4. Evaluate on Chronological Hold-Out Test Set
    test_probs = model.predict(X_test_2d, verbose=0)
    y_pred = np.argmax(test_probs, axis=1)

    print("\n--- Keras Criticality Classifier Evaluation (Test Set) ---")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=list(range(num_classes)),
            target_names=class_names,
            zero_division=0,
        )
    )
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=list(range(num_classes))))

    # 5. Save Keras Model & Preprocessor Bundle for LangChain Integration
    keras_model_path = models_dir / "criticality_nn.keras"
    model.save(keras_model_path)

    preprocessor_bundle = {
        "imputer": imputer,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "feature_columns": available_features,
        "class_names": class_names,
        "latest_buffer": infra_df.tail(30).copy(),
    }
    prep_path = models_dir / "criticality_preprocessor.joblib"
    joblib.dump(preprocessor_bundle, prep_path)

    metadata_path = models_dir / "criticality_nn_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_type": "KerasDenseNN",
                "keras_model_file": keras_model_path.name,
                "preprocessor_file": prep_path.name,
                "feature_columns": available_features,
                "classes": class_names,
                "train_rows": len(X_train_2d),
                "test_rows": len(X_test_2d),
            },
            f,
            indent=2,
        )

    print("\nSaved criticality classification artifacts:")
    print(f"  Keras model  -> {keras_model_path}")
    print(f"  Preprocessor -> {prep_path}")
    print(f"  Metadata     -> {metadata_path}")


if __name__ == "__main__":
    main()
