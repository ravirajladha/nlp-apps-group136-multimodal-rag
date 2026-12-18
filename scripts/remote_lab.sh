#!/usr/bin/env bash
# One-shot run on the Remote Lab (Prayogshala, Linux). From the repo folder:
#     bash scripts/remote_lab.sh
# Installs, downloads the dataset, builds the index, runs the tests and the notebook, then starts the web app.
# Every step's output is saved in remote_lab_logs/ (execution evidence for the submission).
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=remote_lab_logs
mkdir -p "$LOG"
step() { echo; echo "=== $1  ($(date '+%F %T'), host $(hostname))"; }

{ step "environment"; uname -a; python3 --version; nproc; free -h || true; } 2>&1 | tee "$LOG/00_environment.txt"

if [ ! -f app/.env ]; then
  read -r -s -p "Paste your OpenAI API key (input hidden), then Enter: " KEY; echo
  printf 'OPENAI_API_KEY=%s\n' "$KEY" > app/.env
fi

{ step "install"
  [ -d .venv ] || python3 -m venv .venv
  source .venv/bin/activate
  pip install -q --upgrade pip
  pip install -q torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
  pip install -q -r requirements.txt
  pip list 2>/dev/null | grep -iE "torch|pymupdf|faiss|sentence|fastapi|openai|nbconvert" ; } 2>&1 | tee "$LOG/01_install.txt"
source .venv/bin/activate

{ step "dataset"; python scripts/fetch_data.py; } 2>&1 | tee "$LOG/02_fetch_data.txt"
{ step "index (ingest)"; python scripts/ingest_corpus.py; } 2>&1 | grep -v "Loading weights" | tee "$LOG/03_ingest.txt"
{ step "tests"; python -m pytest tests -q -p no:cacheprovider --color=no; } 2>&1 | tee "$LOG/04_pytest.txt"
{ step "notebook"
  python -m ipykernel install --user --name group136 --display-name "Python (group136)"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 \
      --ExecutePreprocessor.kernel_name=group136 notebooks/Group136_Multimodal_RAG.ipynb
  echo "notebook executed: notebooks/Group136_Multimodal_RAG.ipynb"; } 2>&1 | tee "$LOG/05_notebook.txt"

step "web app"
echo "Open Firefox (inside this desktop) at:  http://localhost:8000      (Ctrl+C here stops the app)"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 2>&1 | tee "$LOG/06_webapp.txt"
