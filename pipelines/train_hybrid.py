from kfp.dsl import component, Input, Output, Dataset, Model, Metrics


@component(base_image='kfp-a4-base:v1')
def train_hybrid(
    input_dataset: Input[Dataset],
    model_artifact: Output[Model],
    metrics: Output[Metrics],
    n_features: int = 50
):
    """Random Forest classifier with SelectKBest feature selection (hybrid model)."""
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, recall_score, f1_score
    import joblib
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info(f"Starting Hybrid RF+SelectKBest training. n_features={n_features}")
    df = pd.read_csv(input_dataset.path)

    X = df.drop(columns=['isFraud'])
    y = df['isFraud']

    # Cap k to the actual number of features available
    k = min(n_features, X.shape[1])
    logger.info(f"Selecting top {k} features out of {X.shape[1]} total")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Hybrid pipeline: feature selection → Random Forest with balanced class weights
    model = Pipeline([
        ('selector', SelectKBest(score_func=f_classif, k=k)),
        ('classifier', RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            class_weight='balanced',   # cost-sensitive: penalises FN for minority class
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    rec = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)

    metrics.log_metric('internal_val_accuracy', acc)
    metrics.log_metric('internal_val_recall', rec)
    metrics.log_metric('internal_val_f1', f1)
    logger.info(f"Internal Val — Acc: {acc:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")

    joblib.dump(model, model_artifact.path)
    logger.info("Hybrid RF+SelectKBest model saved successfully.")
