# Extend the KFP base image so xgboost/lightgbm/shap/joblib are already present.
# The python:3.10-slim base would require reinstalling all ML deps AND wouldn't
# have xgboost available to unpickle an XGBClassifier model at load time.
ARG BASE_IMAGE=kfp-a4-base:v1
FROM ${BASE_IMAGE}
WORKDIR /app
COPY api.py .
RUN pip install --no-cache-dir \
    "fastapi==0.110.3" "uvicorn[standard]" "prometheus-client"
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
