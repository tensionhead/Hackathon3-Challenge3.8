FROM node:22-bookworm

# Install git, Python venv support, and basic utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    python3 \
    python3-venv \
    python3-pip

# Install Claude Code globally inside the container
RUN npm install -g @anthropic-ai/claude-code

# Switch to the non-root 'node' user for safety
USER node
WORKDIR /workspace
