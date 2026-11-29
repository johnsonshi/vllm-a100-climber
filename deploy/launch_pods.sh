#!/usr/bin/env bash
# Launch pinned A100 dev (Node 0) and eval (Node 1) worker pods in CLIMBER_NAMESPACE.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
set -a
source "$REPO/.env"
set +a

CTX="${CLIMBER_KUBE_CONTEXT:?}"
NS="${CLIMBER_NAMESPACE:-default}"
IMAGE="${CLIMBER_ACR_LOGIN_SERVER:?}/${CLIMBER_IMAGE_REPO:?}:${CLIMBER_IMAGE_TAG:?}"
PULL_SECRET="${CLIMBER_PULL_SECRET:?}"

launch_one() {
  local pod_name="$1"
  local role="$2"
  local node="$3"
  sed \
    -e "s|__POD_NAME__|${pod_name}|g" \
    -e "s|__NAMESPACE__|${NS}|g" \
    -e "s|__ROLE__|${role}|g" \
    -e "s|__NODE__|${node}|g" \
    -e "s|__PULL_SECRET__|${PULL_SECRET}|g" \
    -e "s|__IMAGE__|${IMAGE}|g" \
    "$REPO/deploy/pod_worker.tmpl.yaml" | \
    kubectl --context "$CTX" -n "$NS" apply -f -
}

launch_one "inkling-dev-0" "dev" "${CLIMBER_NODE_DEV:?}"
launch_one "inkling-eval-1" "eval" "${CLIMBER_NODE_EVAL:?}"

echo "[launch] Waiting for pods to become Ready..."
kubectl --context "$CTX" -n "$NS" wait --for=condition=Ready pod/inkling-dev-0 pod/inkling-eval-1 --timeout=600s
kubectl --context "$CTX" -n "$NS" get pods -l app.kubernetes.io/part-of=vllm-a100-climber -o wide
