# The reviewer's workstation: Python image and PDF libraries, ImageMagick and Poppler, and no task data.
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl python3 python3-pil python3-numpy python3-opencv python3-scipy python3-fitz \
    imagemagick poppler-utils ripgrep \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /app/work
WORKDIR /app
