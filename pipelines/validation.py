from kfp.dsl import component, Input, Output, Dataset, Metrics


@component(base_image='kfp-a4-base:v1')
def validate_data(
    input_dataset: Input[Dataset],
    metrics: Output[Metrics]
):
    import pandas as pd
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info("Starting data validation...")
    df = pd.read_csv(input_dataset.path)
    
    # Basic schema checks for IEEE CIS Fraud Detection
    required_cols = ['isFraud', 'TransactionDT', 'TransactionAmt']
    missing_req = [col for col in required_cols if col not in df.columns]
    
    if missing_req:
        logger.error(f"Missing required columns: {missing_req}")
        raise ValueError(f"Schema validation failed. Missing: {missing_req}")
    
    # Log metrics
    fraud_count = int(df['isFraud'].sum())
    total_count = len(df)
    fraud_rate = fraud_count / total_count if total_count > 0 else 0
    
    metrics.log_metric('total_transactions', total_count)
    metrics.log_metric('fraud_rate', fraud_rate)
    
    logger.info(f"Validation successful. Fraud rate: {fraud_rate:.4f}")
