FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends zstd && rm -rf /var/lib/apt/lists/*

# Pinned official Stockfish 19. The universal build picks code for the host CPU.
# It stays at the Debian package path because deployed env files set
# STOCKFISH_PATH=/usr/games/stockfish.
# Also update STOCKFISH_ENGINE_NAME in utils/chess_utils/stockfish.py.
ARG STOCKFISH_TAG=sf_19
ARG STOCKFISH_BUILD=stockfish-linux-x86-64-universal
ARG STOCKFISH_SHA256=9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f
RUN test "$(dpkg --print-architecture)" = "amd64" \
    && python -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], '/tmp/sf.tar.gz')" \
        "https://github.com/official-stockfish/Stockfish/releases/download/${STOCKFISH_TAG}/${STOCKFISH_BUILD}.tar.gz" \
    && echo "${STOCKFISH_SHA256}  /tmp/sf.tar.gz" | sha256sum -c - \
    && mkdir -p /usr/games /usr/share/doc/stockfish \
    && tar -xzOf /tmp/sf.tar.gz "stockfish/${STOCKFISH_BUILD}" > /usr/games/stockfish \
    && tar -xzOf /tmp/sf.tar.gz stockfish/Copying.txt > /usr/share/doc/stockfish/Copying.txt \
    && chmod 755 /usr/games/stockfish \
    && rm /tmp/sf.tar.gz \
    && echo quit | /usr/games/stockfish
ENV STOCKFISH_PATH=/usr/games/stockfish

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install source code as package
COPY pyproject.toml .
COPY src/ ./src/
RUN pip install .

# Copy scripts and app-files (including k8s/job/ for dispatcher)
COPY scripts/ ./scripts/
COPY orchestration/__init__.py orchestration/pipeline_jobs.py ./orchestration/
COPY orchestration/k8s/job/ ./orchestration/k8s/job/
COPY streamlit_app.py .
COPY streamlit_utils/ ./streamlit_utils/
COPY streamlit_pages/ ./streamlit_pages/
COPY streamlit_components/ ./streamlit_components/
COPY .streamlit/ ./.streamlit/

RUN mkdir -p storage

CMD ["streamlit","run","streamlit_app.py","--server.address","0.0.0.0","--server.port","8501"]
