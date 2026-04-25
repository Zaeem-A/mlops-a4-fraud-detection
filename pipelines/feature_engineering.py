from kfp.dsl import component, Input, Output, Dataset


@component(base_image='kfp-a4-base:v1')
def feature_engineering(
    input_dataset: Input[Dataset],
    output_dataset: Output[Dataset],
    imbalance_strategy: str = 'smote'
):
    import pandas as pd
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info(f"Starting feature engineering with imbalance_strategy='{imbalance_strategy}'...")
    df = pd.read_csv(input_dataset.path)

    if 'isFraud' not in df.columns:
        raise ValueError("Target column 'isFraud' not found.")

    X = df.drop(columns=['isFraud'])
    y = df['isFraud']

    logger.info(f"Original target distribution: {y.value_counts().to_dict()}")

    if imbalance_strategy == 'smote':
        logger.info("Applying SMOTE...")
        sampler = SMOTE(random_state=42)
        X_res, y_res = sampler.fit_resample(X, y)
    elif imbalance_strategy == 'undersample':
        logger.info("Applying Random Undersampling...")
        sampler = RandomUnderSampler(random_state=42)
        X_res, y_res = sampler.fit_resample(X, y)
    elif imbalance_strategy == 'none':
        logger.info("No resampling applied.")
        X_res, y_res = X, y
    else:
        raise ValueError(f"Unknown imbalance_strategy: {imbalance_strategy}")

    logger.info(f"Resampled target distribution: {y_res.value_counts().to_dict()}")

    # Recombine
    df_res = pd.concat([X_res, y_res], axis=1)
    
    # Save engineered data
    df_res.to_csv(output_dataset.path, index=False)
    logger.info("Feature engineering complete.")
