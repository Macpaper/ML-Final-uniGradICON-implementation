#!/bin/bash

set -e

cd "$(dirname "$0")"

echo "Creating Python environment..."

python3 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip

pip install -r requirements.txt

mkdir -p datasets
mkdir -p checkpoints
mkdir -p pretrained
mkdir -p results

echo "Installation complete."
echo "Activate with: source .venv/bin/activate"
echo "Add the datasets and pretrained models before running."

