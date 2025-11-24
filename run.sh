#!/bin/bash

# Load environment variables from .env if present
if [ -f .env ]; then
    # shellcheck disable=SC2046
    export $(grep -v '^#' .env | xargs)
fi

echo "[INFO] Running WhatsApp Diagnostic Classifier..."
python3 main.py
echo "[INFO] Done."
