# One image for the two front ends of the project: the HTTP API (app/api.py)
# and the Streamlit app (app/streamlit_app.py). docker-compose.yml starts both.
#
# The image holds the code and its libraries, not the trained models or the
# datasets. They are mounted read-only at run time (docker-compose.yml):
#   * they are not in git (size, and dataset licences: KolektorSDD is CC BY-NC-SA,
#     so weights trained on it should not travel inside an image that might be
#     pushed to a registry);
#   * the image can then be built anywhere, including in continuous integration,
#     and new models need no rebuild.
#
# CPU only: the runners and most servers have no GPU, and the answers take
# milliseconds (the KolektorSDD U-Net about 0.7 s per image). Python is the
# version that trained the models (3.12.12, recorded in every metrics file).

FROM python:3.12.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONPATH=/app/src

WORKDIR /app

# Libraries first, so a code change does not reinstall them. Every version is
# fixed by docker/constraints.txt: the libraries that saved the models at the
# versions that trained them, the rest at the set the image was verified with.
# XGBoost comes as xgboost-cpu (the same module): on Linux the xgboost package
# also installs a 205 MB NVIDIA library (NCCL) that a CPU image never uses.
COPY requirements.txt docker/constraints.txt ./
RUN python -m pip install torch torchvision -c constraints.txt --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install xgboost-cpu -c constraints.txt \
 && grep -v "^xgboost" requirements.txt > /tmp/requirements-no-xgboost.txt \
 && python -m pip install -r /tmp/requirements-no-xgboost.txt -c constraints.txt \
 && python -m pip check \
 && python -m pip freeze > /app/installed-packages.txt

# A user without root rights runs the services.
RUN useradd --create-home --uid 1000 idefect

COPY --chown=idefect:idefect pyproject.toml README.md LICENSE ./
COPY --chown=idefect:idefect configs ./configs
COPY --chown=idefect:idefect src ./src
COPY --chown=idefect:idefect app ./app
COPY --chown=idefect:idefect scripts ./scripts
COPY --chown=idefect:idefect tests ./tests

# Mount points for the models and data (empty in the image).
RUN mkdir -p experiments/results experiments/app experiments/cache data \
 && chown -R idefect:idefect experiments data

USER idefect

EXPOSE 8000 8501

# Default: the API. docker-compose.yml runs the Streamlit app from the same image.
CMD ["uvicorn", "api:app", "--app-dir", "app", "--host", "0.0.0.0", "--port", "8000"]
