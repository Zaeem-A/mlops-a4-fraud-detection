import kfp
from kfp import dsl
from kfp.dsl import pipeline
from ingestion import ingest_data
from validation import validate_data
from preprocessing import preprocess_data
from feature_engineering import feature_engineering
from train_gb import train_gb
from train_lgbm import train_lgbm
from train_hybrid import train_hybrid
from evaluate import evaluate_model
from deploy import deploy_model


@pipeline(
    name="Fraud Detection Pipeline",
    description="End-to-end pipeline for IEEE CIS Fraud Detection with multi-model training and conditional deployment"
)
def fraud_pipeline(
    data_path: str = "s3://mlpipeline/data/train_transaction.csv",
    imbalance_strategy: str = "smote",
    cost_sensitive: bool = True,
    recall_threshold: float = 0.85,
    nrows: int = 100000
):
    # ── 1. Ingestion ─────────────────────────────────────────────────────────
    ingest_task = ingest_data(data_path=data_path, nrows=nrows)
    ingest_task.set_cpu_limit('2').set_memory_limit('6G')
    ingest_task.set_retry(2)

    # ── 2. Validation ────────────────────────────────────────────────────────
    validate_task = validate_data(input_dataset=ingest_task.outputs['output_dataset'])
    validate_task.set_cpu_limit('1').set_memory_limit('2G')

    # ── 3. Preprocessing (runs after validation) ─────────────────────────────
    preprocess_task = preprocess_data(input_dataset=ingest_task.outputs['output_dataset'])
    preprocess_task.after(validate_task)
    preprocess_task.set_cpu_limit('2').set_memory_limit('4G')

    # ── 4. Feature Engineering / Imbalance Handling ───────────────────────────
    fe_task = feature_engineering(
        input_dataset=preprocess_task.outputs['output_dataset'],
        imbalance_strategy=imbalance_strategy
    )
    fe_task.set_cpu_limit('2').set_memory_limit('4G')

    # ── 5. Parallel Model Training ────────────────────────────────────────────
    # XGBoost (Gradient Boosting, cost-sensitive)
    train_gb_task = train_gb(
        input_dataset=fe_task.outputs['output_dataset'],
        cost_sensitive=cost_sensitive
    )
    train_gb_task.set_cpu_limit('4').set_memory_limit('6G')

    # LightGBM (Gradient Boosting, cost-sensitive)
    train_lgbm_task = train_lgbm(
        input_dataset=fe_task.outputs['output_dataset'],
        cost_sensitive=cost_sensitive
    )
    train_lgbm_task.set_cpu_limit('4').set_memory_limit('6G')

    # Hybrid: Random Forest + SelectKBest
    train_hybrid_task = train_hybrid(
        input_dataset=fe_task.outputs['output_dataset']
    )
    train_hybrid_task.set_cpu_limit('4').set_memory_limit('6G')

    # ── 6. Evaluation (XGBoost chosen as primary model for deployment) ────────
    eval_task = evaluate_model(
        test_dataset=fe_task.outputs['output_dataset'],
        model_artifact=train_gb_task.outputs['model_artifact']
    )
    eval_task.set_cpu_limit('2').set_memory_limit('4G')

    # ── 7. Conditional Deployment ─────────────────────────────────────────────
    deploy_task = deploy_model(
        model_artifact=train_gb_task.outputs['model_artifact'],
        eval_metrics=eval_task.outputs['metrics'],
        recall_threshold=recall_threshold
    )
    deploy_task.set_cpu_limit('1').set_memory_limit('2G')


if __name__ == '__main__':
    from kfp import compiler
    compiler.Compiler().compile(
        pipeline_func=fraud_pipeline,
        package_path='fraud_pipeline.yaml'
    )
    print("Pipeline compiled to fraud_pipeline.yaml")
