FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

# Install Chinese font (WenQuanYi Zen Hei) so matplotlib renders Chinese labels cleanly
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-wqy-zenhei fontconfig \
    && fc-cache -fv \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    pandas \
    matplotlib \
    seaborn \
    openpyxl \
    xlrd \
    scipy \
    statsmodels \
    scikit-learn

# Create unprivileged sandbox user (uid=1000, gid=1000)
RUN groupadd -g 1000 sandbox \
    && useradd -u 1000 -g 1000 -m -s /usr/sbin/nologin sandbox \
    && mkdir -p /workspace/data /workspace/charts /tmp/matplotlib \
    && chown -R 1000:1000 /workspace /tmp/matplotlib

USER 1000:1000
WORKDIR /workspace
