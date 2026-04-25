from kfp.dsl import component, Input, Output, Dataset, Model, Metrics

@component(base_image='kfp-a4-base:v1')
def train_gb(
    input_dataset: Input[Dataset],
    model_artifact: Output[Model],
    metrics: Output[Metrics],
    cost_sensitive: bool = True
):
    import pandas as pd
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, recall_score, precision_score
    import joblib
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info(f"Starting GB training. Cost Sensitive: {cost_sensitive}")
    df = pd.read_csv(input_dataset.path)
    
    X = df.drop(columns=['isFraud'])
    y = df['isFraud']
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scale_pos_weight = 1.0
    if cost_sensitive:
        # Heavily penalize false negatives by weighting the positive (fraud) class
        # Typical weight is (num_negative / num_positive), but we can amplify it.
        num_pos = sum(y_train == 1)
        num_neg = sum(y_train == 0)
        if num_pos > 0:
            scale_pos_weight = num_neg / num_pos * 2.0 # amplified penalty
        logger.info(f"Using scale_pos_weight: {scale_pos_weight}")

    model = xgb.XGBClassifier(
        n_estimators=100, 
        max_depth=6, 
        scale_pos_weight=scale_pos_weight,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Internal Validation
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    rec = recall_score(y_val, y_pred, zero_division=0)
    
    metrics.log_metric('internal_val_accuracy', acc)
    metrics.log_metric('internal_val_recall', rec)
    logger.info(f"Internal Val - Acc: {acc:.4f}, Recall: {rec:.4f}")
    
    # Save model
    joblib.dump(model, model_artifact.path)
    logger.info("Model saved successfully.")
