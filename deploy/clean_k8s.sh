#!/usr/bin/env bash
# Clean ONLY vllm-a100-climber-labeled Kubernetes workload objects in the configured namespace.
# NEVER touches cluster lifecycle, node pools, system namespaces, or unrelated secrets/pods.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
set -a
source "$REPO/.env"
set +a

CTX="${CLIMBER_KUBE_CONTEXT:?CLIMBER_KUBE_CONTEXT required}"
NS="${CLIMBER_NAMESPACE:-default}"
LABEL="app.kubernetes.io/part-of=vllm-a100-climber"

echo "[clean_k8s] Cleaning labeled resources ($LABEL) in context=$CTX namespace=$NS"
kubectl --context "$CTX" -n "$NS" delete pods,jobs,deployments,statefulsets,configmaps,pvc \
  -l "$LABEL" --ignore-not-found --wait=true --timeout=120s
echo "[clean_k8s] Remaining pods in $NS:"
kubectl --context "$CTX" -n "$NS" get pods -o wide || true
