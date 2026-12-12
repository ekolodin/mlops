#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
mkdir -p report
.venv/bin/python download_model.py 2>&1 | tee report/download.log
.venv/bin/python export.py 2>&1 | tee report/export.log
.venv/bin/python profile_model.py 2>&1 | tee report/thop.log
.venv/bin/python roofline.py
.venv/bin/python local_check.py 2>&1 | tee report/local_check.log
.venv/bin/python capture_environment.py
.venv/bin/python -m pip freeze > report/requirements.lock.txt
.venv/bin/python render_report.py
