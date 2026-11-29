#!/usr/bin/env bash
# Import base container image into Premium ACR in CLIMBER_AZ_SUBSCRIPTION,
# authenticate via an ACR token + scope map (pull-only), and create the K8s imagePullSecret.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
set -a
source "$REPO/.env"
set +a

SUB="${CLIMBER_AZ_SUBSCRIPTION:?}"
ACR="${CLIMBER_ACR_NAME:?}"
ACR_SERVER="${CLIMBER_ACR_LOGIN_SERVER:?}"
SRC="${CLIMBER_SOURCE_IMAGE:?}"
IMG_REPO="${CLIMBER_IMAGE_REPO:?}"
IMG_TAG="${CLIMBER_IMAGE_TAG:?}"
SCOPE_MAP="${CLIMBER_ACR_SCOPE_MAP:?}"
TOKEN_NAME="${CLIMBER_ACR_TOKEN:?}"
PULL_SECRET="${CLIMBER_PULL_SECRET:?}"
CTX="${CLIMBER_KUBE_CONTEXT:?}"
NS="${CLIMBER_NAMESPACE:-default}"

TARGET_REF="${IMG_REPO}:${IMG_TAG}"
echo "[acr] Importing ${SRC} -> ${ACR_SERVER}/${TARGET_REF} (sub=${SUB})"
az acr import \
  --subscription "$SUB" \
  --name "$ACR" \
  --source "$SRC" \
  --image "$TARGET_REF" \
  --force

echo "[acr] Ensuring pull-only scope map '${SCOPE_MAP}' on ${ACR}"
if az acr scope-map show --subscription "$SUB" --registry "$ACR" --name "$SCOPE_MAP" >/dev/null 2>&1; then
  az acr scope-map update \
    --subscription "$SUB" \
    --registry "$ACR" \
    --name "$SCOPE_MAP" \
    --add-repository "$IMG_REPO" content/read metadata/read >/dev/null
else
  az acr scope-map create \
    --subscription "$SUB" \
    --registry "$ACR" \
    --name "$SCOPE_MAP" \
    --repository "$IMG_REPO" content/read metadata/read \
    --description "Pull-only scope map for vllm-a100-climber" >/dev/null
fi

echo "[acr] Creating/rotating ACR token '${TOKEN_NAME}' bound to '${SCOPE_MAP}'"
if az acr token show --subscription "$SUB" --registry "$ACR" --name "$TOKEN_NAME" >/dev/null 2>&1; then
  TOKEN_PASS="$(az acr token credential generate \
    --subscription "$SUB" \
    --registry "$ACR" \
    --name "$TOKEN_NAME" \
    --password1 \
    --query 'passwords[0].value' -o tsv)"
else
  TOKEN_PASS="$(az acr token create \
    --subscription "$SUB" \
    --registry "$ACR" \
    --name "$TOKEN_NAME" \
    --scope-map "$SCOPE_MAP" \
    --status enabled \
    --query 'credentials.passwords[0].value' -o tsv)"
fi

if [ -z "$TOKEN_PASS" ]; then
  echo "[acr] ERROR: empty token password" >&2
  exit 1
fi

echo "[k8s] Creating/updating docker-registry secret '${PULL_SECRET}' in ${NS}"
kubectl --context "$CTX" -n "$NS" create secret docker-registry "$PULL_SECRET" \
  --docker-server="$ACR_SERVER" \
  --docker-username="$TOKEN_NAME" \
  --docker-password="$TOKEN_PASS" \
  --dry-run=client -o yaml | \
  kubectl --context "$CTX" -n "$NS" label --local -f - \
    "app.kubernetes.io/part-of=vllm-a100-climber" -o yaml | \
  kubectl --context "$CTX" -n "$NS" apply -f -

unset TOKEN_PASS
echo "[acr] Done. Image ${ACR_SERVER}/${TARGET_REF} ready with token+scope-map pull secret '${PULL_SECRET}'."
