#!/usr/bin/env bash
set -e

mkdir ./anomalybot
cd ./anomalybot

python -m venv ./venv

echo "========================================"
echo " Activating virtual environment"
echo "========================================"
source venv/bin/activate

echo "========================================"
echo " Upgrading pip, setuptools, wheel"
echo "========================================"
python -u -m pip install -U pip setuptools wheel

echo "========================================"
echo " Installing NumPy (pinned)"
echo "========================================"
python -u -m pip install -v numpy==1.26.4

echo "========================================"
echo " Installing scikit-learn (native extensions)"
echo "========================================"
python -u -m pip install -v --no-build-isolation scikit-learn

echo "========================================"
echo " Installing Hugging Face core packages"
echo "========================================"
python -u -m pip install -v \
  huggingface_hub \
  transformers \
  accelerate \
  typing_extensions>=4.8.0 \
  pydantic

echo "========================================"
echo " Installing training utilities"
echo "========================================"
python -u -m pip install -v \
  datasets \
  evaluate \
  wandb

echo "========================================"
echo " Installing PEFT"
echo "========================================"
python -u -m pip install -v peft

echo "========================================"
echo " Installing bitsandbytes (slow, CUDA build)"
echo "========================================"
python -u -m pip install -v --no-cache-dir bitsandbytes

echo "========================================"
echo " Verifying imports"
echo "========================================"
python - <<'EOF'
import transformers, peft, bitsandbytes, datasets, sklearn, wandb
print("✅ All imports successful")
EOF

echo "========================================"
echo " ✅ Installation complete"
echo "========================================"