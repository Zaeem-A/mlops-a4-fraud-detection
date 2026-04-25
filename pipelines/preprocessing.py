from kfp.dsl import component, Input, Output, Dataset

@component(base_image='kfp-a4-base:v1')
def preprocess_data(
    input_dataset: Input[Dataset],
    output_dataset: Output[Dataset]
):
    import pandas as pd
    import numpy as np
    from sklearn.impute import SimpleImputer
    import category_encoders as ce
    import logging
    import pickle

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info("Starting preprocessing...")
    df = pd.read_csv(input_dataset.path)
    
    # 1. Handle Missing Values (Advanced Strategies)
    # Numerical: Median imputation
    # Categorical: Constant imputation ('Missing')
    numeric_cols = df.select_dtypes(include=[np.number]).columns.drop('isFraud', errors='ignore')
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns

    num_imputer = SimpleImputer(strategy='median')
    if len(numeric_cols) > 0:
        df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])
        logger.info(f"Imputed {len(numeric_cols)} numerical columns with median.")

    cat_imputer = SimpleImputer(strategy='constant', fill_value='Missing')
    if len(categorical_cols) > 0:
        df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])
        logger.info(f"Imputed {len(categorical_cols)} categorical columns with 'Missing'.")

    # 2. Handle High-Cardinality Categorical Features (Target Encoding)
    # Using TargetEncoder from category_encoders
    if len(categorical_cols) > 0 and 'isFraud' in df.columns:
        target_encoder = ce.TargetEncoder(cols=categorical_cols, smoothing=10)
        df[categorical_cols] = target_encoder.fit_transform(df[categorical_cols], df['isFraud'])
        logger.info("Applied Target Encoding to categorical features.")

    # Save preprocessed data
    df.to_csv(output_dataset.path, index=False)
    logger.info("Preprocessing complete.")
