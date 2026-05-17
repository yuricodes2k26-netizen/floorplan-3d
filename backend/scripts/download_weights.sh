#!/usr/bin/env bash
set -e
mkdir -p backend/weights
if [ -f backend/weights/model_best_val_loss_var.pkl ]; then
  echo "Weights already present"
  exit 0
fi
# URL from CubiCasa README — verify before running; may have rotted
WEIGHTS_URL="<URL FROM CUBICASA README>"
curl -L -o backend/weights/model_best_val_loss_var.pkl "$WEIGHTS_URL"
echo "Weights downloaded"
