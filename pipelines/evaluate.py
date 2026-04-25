from kfp.dsl import component, Input, Output, Dataset, Model, Metrics, ClassificationMetrics, HTML


@component(base_image='kfp-a4-base:v1')
def evaluate_model(
    test_dataset: Input[Dataset],
    model_artifact: Input[Model],
    metrics: Output[Metrics],
    confusion_matrix: Output[ClassificationMetrics],
    shap_plots: Output[HTML]
):
    import pandas as pd
    import joblib
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score, confusion_matrix as cm
    )
    import shap
    import matplotlib.pyplot as plt
    import logging
    import base64
    from io import BytesIO

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info("Starting evaluation...")
    df = pd.read_csv(test_dataset.path)
    X = df.drop(columns=['isFraud'])
    y = df['isFraud']

    model = joblib.load(model_artifact.path)
    y_pred = model.predict(X)
    
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X)[:, 1]
    else:
        y_prob = y_pred

    # Metrics calculation
    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, zero_division=0)
    rec = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    auc = roc_auc_score(y, y_prob)

    metrics.log_metric('accuracy', acc)
    metrics.log_metric('precision', prec)
    metrics.log_metric('recall', rec)
    metrics.log_metric('f1_score', f1)
    metrics.log_metric('auc_roc', auc)

    logger.info(f"Evaluation results - Acc: {acc}, Prec: {prec}, Rec: {rec}, F1: {f1}, AUC: {auc}")

    # Confusion Matrix
    matrix = cm(y, y_pred)
    confusion_matrix.log_confusion_matrix(
        ['Benign', 'Fraud'],
        matrix.tolist()
    )

    # SHAP Explainability (Task 9)
    logger.info("Generating SHAP explanations...")
    # Using a small background dataset for speed
    X_sample = X.sample(n=min(100, len(X)), random_state=42)
    
    try:
        explainer = shap.Explainer(model, X_sample)
        shap_values = explainer(X_sample)
        
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, show=False)
        
        buf = BytesIO()
        plt.savefig(buf, format="png", bbox_inches='tight')
        plt.close()
        
        encoded = base64.b64encode(buf.getvalue()).decode('utf-8')
        html_content = (
            f"<h2>SHAP Feature Importance</h2>"
            f"<img src='data:image/png;base64,{encoded}'/>"
        )
        
        with open(shap_plots.path, 'w') as f:
            f.write(html_content)
        logger.info("SHAP plot generated.")
    except Exception as e:
        logger.error(f"SHAP generation failed: {e}")
        with open(shap_plots.path, 'w') as f:
            f.write(f"<p>SHAP generation failed: {e}</p>")
