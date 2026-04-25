from kfp.dsl import component, Output, Dataset


@component(base_image='kfp-a4-base:v1')
def ingest_data(
    data_path: str,
    output_dataset: Output[Dataset],
    nrows: int = 100000
):
    import pandas as pd
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info(f"Ingesting data from {data_path} (nrows={nrows})")

    try:
        nrows_arg = nrows if nrows > 0 else None

        if data_path.startswith('s3://'):
            import boto3
            import tempfile
            import os
            from botocore.client import Config
            parts = data_path[5:].split('/', 1)
            bucket, key = parts[0], parts[1]
            s3 = boto3.client(
                's3',
                endpoint_url='http://minio-service.kubeflow:9000',
                aws_access_key_id='minio',
                aws_secret_access_key='minio123',
                config=Config(signature_version='s3v4'),
                region_name='us-east-1'
            )
            tmp = tempfile.mktemp(suffix='.csv')
            s3.download_file(bucket, key, tmp)
            df = pd.read_csv(tmp, nrows=nrows_arg)
            os.remove(tmp)
        else:
            df = pd.read_csv(data_path, nrows=nrows_arg)

        logger.info(f"Dataset loaded. Shape: {df.shape}")
        df.to_csv(output_dataset.path, index=False)
        logger.info(f"Data saved to {output_dataset.path}")

    except Exception as e:
        logger.error(f"Failed to ingest data: {str(e)}")
        raise e
