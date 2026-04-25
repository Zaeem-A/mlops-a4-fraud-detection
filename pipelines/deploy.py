from kfp.dsl import component, Input, Output, Model, Metrics


@component(base_image='kfp-a4-base:v1')
def deploy_model(
    model_artifact: Input[Model],
    eval_metrics: Input[Metrics],
    deployed_model: Output[Model],
    recall_threshold: float = 0.85
):
    """
    Conditional deployment: copies model to production path only if
    recall >= recall_threshold.  Logs deployment_status for downstream use.
    """
    import shutil
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Read recall from the evaluation metrics artifact
    recall = eval_metrics.metadata.get('recall', 0.0)
    logger.info(f"Deployment check — Recall: {recall:.4f}, Threshold: {recall_threshold}")

    if recall >= recall_threshold:
        logger.info("Recall meets threshold. Deploying model to production path.")
        shutil.copy(model_artifact.path, deployed_model.path)
        deployed_model.metadata['deployment_status'] = 'deployed'
        deployed_model.metadata['recall_at_deploy'] = recall
        logger.info("Model deployed successfully.")
    else:
        logger.warning(
            f"Recall {recall:.4f} is below threshold {recall_threshold}. "
            "Model NOT deployed."
        )
        # Still write a placeholder so the output artifact is valid
        with open(deployed_model.path, 'w') as f:
            f.write('skipped')
        deployed_model.metadata['deployment_status'] = 'skipped'
        deployed_model.metadata['recall_at_deploy'] = recall
