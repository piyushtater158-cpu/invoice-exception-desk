# Cloud Run deploy image. Built via `gcloud run deploy --source .` (remote
# Cloud Build) -- no local Docker daemon required, see README's Deployment
# section for the exact command and flags.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DOCLING_ARTIFACTS_PATH=/opt/docling-models \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    SEED_SOURCE=snapshot \
    INVOICE_EXCEPTION_DESK_SKIP_DOTENV=1 \
    LLM_PROVIDER=openvino \
    LOCAL_DEVICE=CPU \
    LOCAL_MODEL=/opt/models/phi4-mini-ov

WORKDIR /app

# libgomp1: OpenMP runtime torch needs. libglib/libgl: opencv's runtime deps,
# pulled in transitively by rapidocr.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 libglib2.0-0 libgl1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
# --extra-index-url (PyTorch's own documented CPU-only install pattern) lets
# pip resolve docling's torch dependency against the CPU-only wheel index
# first. Without this, resolving docling on linux/amd64 pulls the default
# PyPI torch wheel plus the nvidia-* CUDA runtime wheels (~2.5-3GB) for a
# container that has no GPU.
RUN pip install --no-cache-dir \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -r requirements.txt

# Pre-bake Docling's model weights at build time so a cold-started container
# never reaches Hugging Face Hub on a reviewer's first upload. Only the
# three the invoice/PO/GRN path actually uses (docling_adapter.py's pipeline
# options: do_ocr + do_table_structure, RapidOcrOptions(backend="onnxruntime"))
# -- code_formula / picture_classifier / form_field_classifier are skipped
# since every enrichment that would need them is off by default.
# --rapidocr-backend-lang onnxruntime:ch fetches the ONNX OCR weights this
# adapter actually loads; the default download set also pulls torch .pth
# files that torch 2.16 cannot read.
# DOCLING_ARTIFACTS_PATH (set above) makes this self-verifying: if a model
# this app actually needs was skipped here, Docling raises a clear error
# naming the exact missing path at first use -- never a silent HF Hub fetch.
RUN docling-tools models download -o /opt/docling-models layout tableformer rapidocr --rapidocr-backend-lang onnxruntime:ch

# Pre-bake the extraction model itself at build time -- same reasoning as
# Docling's weights above, now for the LLM that reads the invoice/PO/GRN.
# This is what makes LOCAL_MODEL (set above) resolvable with zero network
# access at request time: a real /documents/submit upload is extracted
# in-process by llm_client.OpenVINOClient, never routed to an external
# model provider. OpenVINO/Phi-4-mini-instruct-int4-gq-ov is the official
# HuggingFace-hosted INT4 (NNCF-compressed) OpenVINO IR export of
# microsoft/Phi-4-mini-instruct (MIT-licensed base model); measured locally
# against the golden set on CPU: 100% parse, 1.00 extraction, 14/14 match,
# p50 4.98s (README's "Running it" section, eval_results/20261223-214501.md).
# OpenVINOClient._load_pipeline() raises a clear error naming the missing
# path if this bake is ever wrong -- never a silent HF Hub fetch, same
# self-verifying property as Docling's weights.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('OpenVINO/Phi-4-mini-instruct-int4-gq-ov', local_dir='/opt/models/phi4-mini-ov')"

COPY . .

# Cloud Run sets $PORT at runtime (defaults it to 8080); exec so uvicorn is
# PID 1 and receives Cloud Run's SIGTERM directly on scale-down, rather than
# a shell swallowing it and forcing a 10s kill. Single worker: /documents/
# submit mutates in-process state (app.state.pos/grns) -- two workers would
# give a reviewer inconsistent results depending on which process served
# which request. Scale via Cloud Run instances, not uvicorn workers.
EXPOSE 8080
CMD exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1
