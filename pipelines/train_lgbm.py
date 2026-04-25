from kfp.dsl import component, Input, Output, Dataset, Model, Metrics


@component(base_image='kfp-a4-base:v1')
def train_lgbm(
    input_dataset: Input[Dataset],
    model_artifact: Output[Model],
    metrics: Output[Metrics],
    cost_sensitive: bool = True
):
    import pandas as pd
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, recall_score
    import joblib
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info(f"Starting LightGBM training. Cost Sensitive: {cost_sensitive}")
    df = pd.read_csv(input_dataset.path)

    X = df.drop(columns=['isFraud'])
    y = df['isFraud']

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Dynamically compute scale_pos_weight to penalize false negatives
    scale_pos_weight = 1.0
    if cost_sensitive:
        num_pos = (y_train == 1).sum()
        num_neg = (y_train == 0).sum()
        if num_pos > 0:
            scale_pos_weight = (num_neg / num_pos) * 2.0  # amplified FN penalty
        logger.info(f"Using scale_pos_weight: {scale_pos_weight:.4f}")

    model = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        verbose=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    rec = recall_score(y_val, y_pred, zero_division=0)

    metrics.log_metric('internal_val_accuracy', acc)
    metrics.log_metric('internal_val_recall', rec)
    logger.info(f"Internal Val — Acc: {acc:.4f}, Recall: {rec:.4f}")

    joblib.dump(model, model_artifact.path)
    logger.info("LightGBM model saved successfully.")
