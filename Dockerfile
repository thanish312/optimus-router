# syntax=docker/dockerfile:1.7
ARG BASE_IMAGE=optimus-router-base:v4
FROM ${BASE_IMAGE}

ENV REMOTE_BUDGET=0

# Compatibility with the already-built dual-model base: fresh v4 bases use
# model.gguf directly, while the existing cached base stores Qwen as qwen.gguf.
RUN if [ ! -e /opt/optimus/models/model.gguf ] && [ -e /opt/optimus/models/qwen.gguf ]; then \
      ln -s qwen.gguf /opt/optimus/models/model.gguf; \
    fi

COPY app /opt/optimus/app
RUN python -m py_compile /opt/optimus/app/*.py

ENTRYPOINT ["python", "-m", "app.main"]
