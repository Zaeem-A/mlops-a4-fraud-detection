#!/usr/bin/env bash
set -euo pipefail

# ──────────────────────────────────────────────────────────────────────────────
# install_a4_infra.sh — Infrastructure setup for MLOps Assignment 4
#
# What this script does (in order):
#   1.  Pre-flight checks
#   2.  Install kubectl, minikube, helm
#   3.  Setup Python virtual environment (needed early for minio upload + dashboard import)
#   4.  Start Minikube (6 CPUs, 6 GB RAM, 10 GB disk)
#   5.  Deploy Kubeflow Pipelines v2.3.0
#       + Patch broken GCR images:
#         - minio         → minio/minio:RELEASE.2021-06-17T00-10-46Z
#         - argoexec      → quay.io/argoproj/argoexec:v3.4.17
#         (gcr.io/ml-pipeline/* images were deleted from GCR; see PROGRESS.md Issues 3 & 5)
#       NOTE: ml-pipeline-ui stays in ImagePullBackOff — gcr.io/ml-pipeline/frontend
#             is permanently gone. Use the ml-pipeline API on port 8888 instead.
#   6.  Upload IEEE CIS dataset to minio (replaces broken minikube cp approach;
#       see PROGRESS.md Issue 6 — minikube cp puts files on the node, not pod-visible)
#   7.  Setup fraud-experiments namespace, ResourceQuota, PVC
#   8.  Deploy Kube-Prometheus-Stack via Helm (--timeout 10m --atomic)
#   9.  Apply fraud-detection PrometheusRule
#   10. Import Grafana dashboards via API (password fetched from K8s secret)
#   11. Build kfp-a4-base:v1 Docker image inside Minikube
# ──────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

KFP_VERSION=2.3.0
# Replacement images for broken GCR images (see PROGRESS.md Issues 3 & 5)
MINIO_REPLACEMENT="minio/minio:RELEASE.2021-06-17T00-10-46Z"
ARGOEXEC_REPLACEMENT="quay.io/argoproj/argoexec:v3.4.17"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
NC='\033[0m'

step_num=0
step() {
    step_num=$((step_num + 1))
    echo -e "\n${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${CYAN}  Step ${step_num}: $1${NC}"
    echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}
ok()   { echo -e "  ${GREEN}[OK]${NC} $1"; }
warn() { echo -e "  ${YELLOW}[WARN]${NC} $1"; }
fail() { echo -e "  ${RED}[FAIL]${NC} $1"; exit 1; }

# ── Step 1: Pre-flight ────────────────────────────────────────────────────────
step "Pre-flight checks"
for cmd in curl sudo docker python3; do
    command -v "$cmd" &>/dev/null || fail "'$cmd' is not installed."
done
docker info &>/dev/null || fail "Docker daemon is not running."
ok "Pre-flight passed"

# ── Step 2: Install prerequisites ────────────────────────────────────────────
step "Install prerequisites (helm, minikube)"
if ! command -v helm &>/dev/null; then
    curl -fsSL -o /tmp/get_helm.sh \
        https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3
    chmod 700 /tmp/get_helm.sh && /tmp/get_helm.sh && rm /tmp/get_helm.sh
    ok "Helm installed ($(helm version --short))"
else
    ok "Helm already installed ($(helm version --short))"
fi

if ! command -v minikube &>/dev/null; then
    curl -fsSLo /tmp/minikube \
        https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
    chmod +x /tmp/minikube && sudo mv /tmp/minikube /usr/local/bin/minikube
    ok "Minikube installed"
else
    ok "Minikube already installed ($(minikube version --short))"
fi

# ── Step 3: Python virtual environment ───────────────────────────────────────
# Done here (early) because later steps need .venv/bin/python3 for minio
# uploads (Step 6) and Grafana dashboard imports (Step 10).
step "Setup Python Virtual Environment"
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt -q
ok "Virtual environment ready at .venv/"

# ── Step 4: Start Minikube ───────────────────────────────────────────────────
step "Start Minikube cluster"
if minikube status --format='{{.Host}}' 2>/dev/null | grep -q "Running"; then
    warn "Minikube already running. Skipping start."
    warn "For a completely clean cluster, stop first with: minikube delete"
else
    echo "  Starting Minikube (cpus=6, memory=6144MB, disk=10g)..."
    minikube start --cpus=6 --memory=6144 --disk-size=10g --driver=docker
    ok "Minikube started"
fi

# ── Step 5: Deploy Kubeflow Pipelines + patch broken GCR images ──────────────
step "Deploy Kubeflow Pipelines v${KFP_VERSION}"

if ! kubectl get namespace kubeflow &>/dev/null; then
    echo "  Applying cluster-scoped resources..."
    kubectl apply -k \
        "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=${KFP_VERSION}"
    kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
    echo "  Applying platform-agnostic manifests..."
    kubectl apply -k \
        "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=${KFP_VERSION}"
    ok "KFP manifests applied"
else
    warn "Kubeflow namespace already exists — skipping manifest apply."
fi

# ── Fix: minio image deleted from GCR (PROGRESS.md Issue 3) ──────────────────
echo "  Checking minio deployment image..."
MINIO_IMG=$(kubectl get deployment minio -n kubeflow \
    -o jsonpath='{.spec.template.spec.containers[0].image}' 2>/dev/null || echo "")
if echo "$MINIO_IMG" | grep -q "gcr.io"; then
    warn "minio uses deleted GCR image (${MINIO_IMG}). Patching to ${MINIO_REPLACEMENT}..."
    eval "$(minikube docker-env)"
    docker pull "$MINIO_REPLACEMENT"
    eval "$(minikube docker-env --unset)"
    kubectl set image deployment/minio \
        minio="$MINIO_REPLACEMENT" -n kubeflow
    kubectl patch deployment minio -n kubeflow -p \
        '{"spec":{"template":{"spec":{"containers":[{"name":"minio","imagePullPolicy":"Never"}]}}}}'
    kubectl rollout status deployment/minio -n kubeflow --timeout=120s
    # ml-pipeline crashes on startup if minio isn't ready; restart it now
    kubectl rollout restart deployment/ml-pipeline -n kubeflow
    kubectl rollout status deployment/ml-pipeline -n kubeflow --timeout=120s
    ok "minio patched to ${MINIO_REPLACEMENT}"
else
    ok "minio image OK (${MINIO_IMG})"
fi

# ── Fix: argoexec image deleted from GCR (PROGRESS.md Issue 5) ───────────────
echo "  Checking argoexec image in workflow-controller..."
ARGOEXEC_IMG=$(kubectl get deployment workflow-controller -n kubeflow \
    -o jsonpath='{.spec.template.spec.containers[0].args}' 2>/dev/null \
    | tr '[],' '\n' | grep "argoexec" | tr -d ' "' || echo "")
if echo "$ARGOEXEC_IMG" | grep -q "gcr.io"; then
    warn "workflow-controller uses deleted GCR argoexec (${ARGOEXEC_IMG}). Patching..."
    eval "$(minikube docker-env)"
    docker pull "$ARGOEXEC_REPLACEMENT"
    eval "$(minikube docker-env --unset)"
    # Replace the broken argoexec arg value in the deployment spec
    kubectl get deployment workflow-controller -n kubeflow -o json | \
        .venv/bin/python3 -c "
import json, sys
REPLACEMENT = '${ARGOEXEC_REPLACEMENT}'
d = json.load(sys.stdin)
args = d['spec']['template']['spec']['containers'][0].get('args', [])
d['spec']['template']['spec']['containers'][0]['args'] = [
    REPLACEMENT if 'argoexec' in a else a for a in args
]
print(json.dumps(d))
" | kubectl replace -f -
    kubectl rollout status deployment/workflow-controller -n kubeflow --timeout=120s
    ok "argoexec patched to ${ARGOEXEC_REPLACEMENT}"
else
    ok "argoexec image OK"
fi

# ── Wait for KFP core pods ────────────────────────────────────────────────────
echo "  Waiting for KFP core deployments to be ready..."
for dep in ml-pipeline minio mysql workflow-controller \
           ml-pipeline-persistenceagent ml-pipeline-scheduledworkflow; do
    kubectl rollout status deployment/"$dep" -n kubeflow --timeout=180s
done
ok "KFP core pods ready"
warn "ml-pipeline-ui will remain in ImagePullBackOff — gcr.io/ml-pipeline/frontend is"
warn "permanently deleted from GCR. Use the ml-pipeline API on port 8888 instead."

# ── Step 6: Upload dataset to minio ──────────────────────────────────────────
# minikube cp is NOT used here because it copies to the node's filesystem.
# Pipeline pods run in containers that cannot see the node's /tmp. (PROGRESS.md Issue 6)
step "Upload IEEE CIS dataset to minio (s3://mlpipeline/data/train_transaction.csv)"
DATA_SRC="$SCRIPT_DIR/data/ieee-fraud-detection/train_transaction.csv"
if [ ! -f "$DATA_SRC" ]; then
    warn "Dataset not found at $DATA_SRC — skipping upload."
    warn "Place train_transaction.csv there and re-run this step manually."
else
    # Port-forward minio to a local port for the upload
    kubectl port-forward svc/minio-service -n kubeflow 19000:9000 &
    PF_PID=$!
    echo "  Waiting for minio port-forward to be ready..."
    until curl -s http://localhost:19000/minio/health/live &>/dev/null; do sleep 1; done

    DATA_SRC_PATH="$DATA_SRC" .venv/bin/python3 - <<'PYEOF'
import boto3, os, sys
from botocore.client import Config

data_src = os.environ['DATA_SRC_PATH']
s3 = boto3.client(
    's3',
    endpoint_url='http://localhost:19000',
    aws_access_key_id='minio',
    aws_secret_access_key='minio123',
    config=Config(signature_version='s3v4'),
    region_name='us-east-1'
)
bucket, key = 'mlpipeline', 'data/train_transaction.csv'
try:
    s3.head_object(Bucket=bucket, Key=key)
    print(f'  Dataset already in minio at s3://{bucket}/{key} — skipping upload.')
    sys.exit(0)
except Exception:
    pass
print(f'  Uploading {data_src} ...')
s3.upload_file(data_src, bucket, key)
print(f'  Upload complete → s3://{bucket}/{key}')
PYEOF

    kill "$PF_PID" 2>/dev/null || true
    ok "Dataset at s3://mlpipeline/data/train_transaction.csv"
fi

# ── Step 7: fraud-experiments namespace, quotas, PVC ─────────────────────────
step "Setup fraud-experiments namespace, ResourceQuota, and PVC"
kubectl create namespace fraud-experiments --dry-run=client -o yaml | kubectl apply -f -
cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: ResourceQuota
metadata:
  name: fraud-quota
  namespace: fraud-experiments
spec:
  hard:
    requests.cpu: "4"
    requests.memory: 8Gi
    limits.cpu: "6"
    limits.memory: 10Gi
    pods: "20"
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: fraud-artifacts-pvc
  namespace: fraud-experiments
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 10Gi
EOF
ok "fraud-experiments namespace, quotas, and PVC ready"

# ── Step 8: Deploy Prometheus + Grafana ──────────────────────────────────────
# Uses helm upgrade --install so the command is idempotent.
# --atomic rolls back on failure; --timeout 10m gives CRD hooks time to complete.
# (PROGRESS.md Issues 2 & 10: plain 'helm install' timed out / left release in failed state)
step "Deploy Kube-Prometheus-Stack"
helm repo add prometheus-community \
    https://prometheus-community.github.io/helm-charts 2>/dev/null || true
helm repo update

kubectl create namespace monitoring --dry-run=client -o yaml | kubectl apply -f -

HELM_STATUS=$(helm status monitoring -n monitoring -o json 2>/dev/null \
    | .venv/bin/python3 -c \
        "import json,sys; print(json.load(sys.stdin).get('info',{}).get('status',''))" \
    2>/dev/null || echo "")

if [ "$HELM_STATUS" = "deployed" ]; then
    warn "Prometheus stack already in 'deployed' state — skipping."
else
    echo "  Running helm upgrade --install (timeout 10m, atomic)..."
    helm upgrade --install monitoring prometheus-community/kube-prometheus-stack \
        --namespace monitoring \
        --timeout 10m \
        --atomic
    ok "Prometheus & Grafana deployed"
fi

# ── Step 9: Apply fraud-detection PrometheusRule ──────────────────────────────
step "Apply fraud-detection PrometheusRule"
kubectl apply -f "$SCRIPT_DIR/monitoring/prometheus_rules.yaml"
ok "PrometheusRule 'fraud-detection-alerts' applied to monitoring namespace"

# ── Step 10: Import Grafana dashboards ────────────────────────────────────────
# kube-prometheus-stack generates a random admin password at install time — do
# NOT use the hardcoded 'prom-operator' default. (PROGRESS.md Issue 11)
step "Import Grafana dashboards"
echo "  Waiting for Grafana deployment to be ready..."
kubectl rollout status deployment/monitoring-grafana -n monitoring --timeout=120s

GRAFANA_PASS=$(kubectl get secret -n monitoring monitoring-grafana \
    -o jsonpath='{.data.admin-password}' | base64 -d)

# Port-forward to a non-standard local port to avoid conflicts
kubectl port-forward svc/monitoring-grafana -n monitoring 13000:80 &
GF_PF_PID=$!
echo "  Waiting for Grafana API to be reachable..."
until curl -s "http://localhost:13000/api/health" &>/dev/null; do sleep 1; done

DASH_DIR="$SCRIPT_DIR/monitoring/grafana"
for f in "$DASH_DIR"/*.json; do
    DASHBOARD_FILE="$f" GRAFANA_PASS="$GRAFANA_PASS" .venv/bin/python3 - <<'PYEOF'
import json, os, sys, urllib.request, urllib.error, base64

f    = os.environ['DASHBOARD_FILE']
pwd  = os.environ['GRAFANA_PASS']
url  = 'http://localhost:13000/api/dashboards/import'
cred = base64.b64encode(f'admin:{pwd}'.encode()).decode()

d = json.load(open(f))
d.pop('id', None)
d.pop('uid', None)
payload = json.dumps({'dashboard': d, 'overwrite': True, 'folderId': 0}).encode()

req = urllib.request.Request(url, data=payload, method='POST', headers={
    'Content-Type': 'application/json',
    'Authorization': f'Basic {cred}',
})
try:
    with urllib.request.urlopen(req) as resp:
        r = json.load(resp)
        print(f"  Imported: {r.get('title', 'unknown')}")
except urllib.error.HTTPError as e:
    print(f'  ERROR importing {f}: {e.code} {e.read().decode()}', file=sys.stderr)
    sys.exit(1)
PYEOF
done

kill "$GF_PF_PID" 2>/dev/null || true
ok "All Grafana dashboards imported"

# ── Step 11: Build kfp-a4-base Docker image ───────────────────────────────────
step "Build kfp-a4-base:v1 Docker image in Minikube"
eval "$(minikube docker-env)"
echo "  Building kfp-a4-base:v1..."
docker build -t kfp-a4-base:v1 -f Dockerfile.kfp .
eval "$(minikube docker-env --unset)"
ok "Docker image kfp-a4-base:v1 built"

# ── Done ─────────────────────────────────────────────────────────────────────
GRAFANA_PASS_DISPLAY=$(kubectl get secret -n monitoring monitoring-grafana \
    -o jsonpath='{.data.admin-password}' | base64 -d 2>/dev/null || echo "<see K8s secret>")

echo -e "\n${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  Setup complete! Next steps:${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "  1. Port-forward the KFP API and compile + submit the pipeline:"
echo "       kubectl port-forward svc/ml-pipeline -n kubeflow 8888:8888 &"
echo "       cd pipelines && ../.venv/bin/python pipeline.py"
echo "       # Then submit via kfp.Client(host='http://localhost:8888')"
echo ""
echo "  2. After the pipeline SUCCEEDS, download the deployed model:"
echo "       kubectl port-forward svc/minio-service -n kubeflow 9000:9000 &"
echo "       # List artifacts: s3://mlpipeline/v2/artifacts/ (see PROGRESS.md)"
echo "       # Download the deploy-model artifact to /tmp/production_model.joblib"
echo ""
echo "  3. Start the serving API:"
echo "       MODEL_PATH=/tmp/production_model.joblib \\"
echo "         .venv/bin/uvicorn serving.api:app --host 0.0.0.0 --port 8000 &"
echo ""
echo "  4. Run the drift simulation:"
echo "       .venv/bin/python scripts/simulate_drift.py \\"
echo "         --data-path data/ieee-fraud-detection/train_transaction.csv \\"
echo "         --api-url http://localhost:8000 --n-samples 200"
echo ""
echo "  Grafana (after port-forward svc/monitoring-grafana -n monitoring 3000:80):"
echo "    URL:      http://localhost:3000"
echo "    Username: admin"
echo "    Password: ${GRAFANA_PASS_DISPLAY}"
echo ""
echo "  NOTE: ml-pipeline-ui stays in ImagePullBackOff — gcr.io/ml-pipeline/frontend"
echo "        is permanently deleted from GCR. Use the ml-pipeline API (port 8888)."
