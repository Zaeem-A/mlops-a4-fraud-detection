# MLOps Assignment 4: End-to-End Fraud Detection System

This repository contains the infrastructure, pipeline, and monitoring code for the IEEE CIS Fraud Detection System, as required by Assignment 4.

## 1. Context: Learnings from the Previous Assignment (A3)
Based on the successful deployment of the breast cancer prediction pipeline in Assignment 3, we gathered several critical learnings that serve as the foundation for this assignment:
* **Infrastructure**: We utilized Minikube and Kubeflow Pipelines (KFP) for orchestrating ML workflows. We learned how to write robust setup scripts to initialize the cluster and build Docker images directly inside Minikube to avoid external registry dependencies.
* **Component Communication**: We learned that passing large data strings between components can crash the Argo executor due to `ARG_MAX` limits. Artifact passing via persistent storage (MinIO) is required.
* **Orchestration**: We gained experience running parallel model training branches (SVM, RF, NN) and utilizing optimization techniques (Genetic Algorithms, Particle Swarm Optimization).

## 2. Objectives: What Needs to be Done in Assignment 4
This assignment scales up the complexity significantly by introducing continuous operations and advanced modeling techniques for a high-volume fraud detection scenario:
* **Advanced Infrastructure**: Setup Kubeflow with Persistent Volumes, Resource Quotas, and isolated namespaces.
* **Complex Data Engineering**: Handle advanced missing value imputation, high-cardinality categorical features (Target Encoding), and extreme class imbalance (SMOTE).
* **Cost-Sensitive Learning**: Implement Gradient Boosting models (XGBoost/LightGBM) that heavily penalize false negatives (fraud missed).
* **Observability & Monitoring**: Deploy Prometheus and Grafana inside the cluster via Helm. Monitor system health, API latency, model performance (Recall, FPR), and data drift.
* **CI/CD & Intelligent Retraining**: Build a GitHub Actions CI/CD pipeline that builds images, runs tests, and deploys the pipeline. Integrate Prometheus alerts to automatically trigger the CI/CD pipeline when data drift is detected or model recall drops.
* **Explainability**: Integrate SHAP to explain why a specific transaction was flagged as fraud.

## 3. Progress: What Has Been Done So Far
* **Infrastructure Setup**: 
  * Created `install_a4_infra.sh` which cleanly creates a new Minikube cluster, installs Kubeflow, sets up an isolated `fraud-experiments` namespace with CPU/Memory quotas, and deploys the `kube-prometheus-stack` via Helm.
* **Docker Environment**: 
  * Created `Dockerfile.kfp` and `requirements.txt` with all new dependencies (`xgboost`, `shap`, `imbalanced-learn`, `prometheus-client`, `evidently`).
* **Kubeflow Pipeline Components** (`pipelines/`):
  * `ingestion.py` & `validation.py`: Data loading and schema validation.
  * `preprocessing.py`: Implemented median/constant imputation and Target Encoding for categoricals.
  * `feature_engineering.py`: Implemented SMOTE for class imbalance.
  * `train_gb.py`: Implemented cost-sensitive XGBoost training by dynamically adjusting `scale_pos_weight`.
  * `evaluate.py`: Calculates comprehensive metrics (AUC, F1, Recall) and generates SHAP feature importance plots.
  * `pipeline.py`: The KFP DSL script connecting all components with retries and resource limits.

## 4. Next Steps: What Needs to be Done Further
* **Complete Pipeline Components**: 
  * Develop `train_hybrid.py` (e.g., Random Forest + SelectKBest).
  * Develop `deploy.py` (Conditional deployment logic if Recall > threshold).
* **Serving Layer** (`serving/`): 
  * Develop the FastAPI Inference Service (`api.py`) that serves the model and exposes a `/metrics` endpoint for Prometheus to scrape.
* **Monitoring & Alerting Layer** (`monitoring/`): 
  * Configure Prometheus Alert Rules (e.g., Alert when Recall < 0.85).
  * Create the Webhook listener (`alert-webhook.py`) that bridges Prometheus alerts to GitHub Actions.
  * Build Grafana Dashboard JSONs for easy import.
* **CI/CD Pipeline** (`.github/workflows/`): 
  * Write the `fraud_pipeline.yml` for automated testing, Docker builds, and KFP pipeline submission.
* **Testing & Simulation** (`scripts/`): 
  * Write `simulate_drift.py` to artificially induce data drift and verify the automated retraining trigger works end-to-end.
