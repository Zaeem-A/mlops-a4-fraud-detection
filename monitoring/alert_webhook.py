"""
Prometheus AlertManager → GitHub Actions bridge.

Receives POST /webhook from Prometheus AlertManager and triggers a
repository_dispatch event on GitHub so the CI/CD pipeline re-runs
the KFP training pipeline.

Environment variables required:
  GITHUB_TOKEN  — personal access token with repo scope
  GITHUB_REPO   — e.g. "username/repo-name"

Run:
  uvicorn alert_webhook:app --host 0.0.0.0 --port 9001
"""

import os
import logging
from typing import List, Dict, Any

import httpx
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Fraud Detection Alert Webhook",
    description="Bridges Prometheus AlertManager alerts to GitHub Actions.",
    version="1.0.0"
)

# Alerts that should trigger automated retraining
RETRAINING_ALERTS = {"FraudRecallLow", "DataDriftDetected"}

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_REPO  = os.getenv("GITHUB_REPO", "")   # e.g. "zaeem/fraud-detection"


# ── AlertManager payload schemas ──────────────────────────────────────────────
class AlertLabel(BaseModel):
    alertname: str = ""
    severity: str = ""

    class Config:
        extra = "allow"   # AlertManager sends many extra labels


class Alert(BaseModel):
    status: str                        # "firing" or "resolved"
    labels: AlertLabel
    annotations: Dict[str, str] = {}
    generatorURL: str = ""
    fingerprint: str = ""


class AlertManagerPayload(BaseModel):
    version: str = "4"
    groupKey: str = ""
    status: str = ""
    receiver: str = ""
    alerts: List[Alert] = []


# ── GitHub dispatch helper ────────────────────────────────────────────────────
async def trigger_github_retraining(alert_name: str, alert_details: Dict[str, Any]):
    if not GITHUB_TOKEN or not GITHUB_REPO:
        logger.error(
            "GITHUB_TOKEN or GITHUB_REPO not set — cannot trigger retraining."
        )
        return False

    url = f"https://api.github.com/repos/{GITHUB_REPO}/dispatches"
    payload = {
        "event_type": "retraining-triggered",
        "client_payload": {
            "triggered_by": alert_name,
            "details": alert_details
        }
    }
    headers = {
        "Authorization": f"token {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.v3+json"
    }

    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(url, json=payload, headers=headers)

    if resp.status_code == 204:
        logger.info(f"GitHub dispatch triggered successfully for alert: {alert_name}")
        return True
    else:
        logger.error(
            f"GitHub dispatch failed — status {resp.status_code}: {resp.text}"
        )
        return False


# ── Webhook endpoint ──────────────────────────────────────────────────────────
@app.post("/webhook")
async def receive_alert(payload: AlertManagerPayload):
    logger.info(
        f"Received AlertManager payload — status={payload.status}, "
        f"alerts={len(payload.alerts)}"
    )

    triggered = []
    for alert in payload.alerts:
        alert_name = alert.labels.alertname
        logger.info(
            f"  Alert: {alert_name} [{alert.status}] "
            f"severity={alert.labels.severity}"
        )

        if alert.status == "firing" and alert_name in RETRAINING_ALERTS:
            success = await trigger_github_retraining(
                alert_name=alert_name,
                alert_details={
                    "severity": alert.labels.severity,
                    "annotations": alert.annotations
                }
            )
            triggered.append({"alert": alert_name, "dispatched": success})

    return {"processed": len(payload.alerts), "retraining_triggered": triggered}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "github_configured": bool(GITHUB_TOKEN and GITHUB_REPO)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("alert_webhook:app", host="0.0.0.0", port=9001, reload=False)
