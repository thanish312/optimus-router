# syntax=docker/dockerfile:1.7
# Fast application image. The expensive compiler, dependencies, models, and
# classifier live in the reusable base image built by Dockerfile.base.
ARG BASE_IMAGE=optimus-router-base:v6
FROM ${BASE_IMAGE}

# Preserve the challenge's zero-outgoing-token default even when an older base
# image was built with a different environment value.
ENV REMOTE_BUDGET=0

COPY app /opt/optimus/app
RUN python -m py_compile /opt/optimus/app/*.py

ENTRYPOINT ["python", "-m", "app.main"]
