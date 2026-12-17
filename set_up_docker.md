## Running Claude Code in Docker

Run Claude Code inside a container with your repository root mounted to /workspace so you can inspect generated files live on your host while keeping the claude agent isolated inside the container.

### 1. Build the Image

From the repository root (works in both Fish and Bash):

```sh
docker build -t hackathon-claude .
```

### 2. Set Up `.venv` Inside the Container

Create `.venv` and install dependencies from inside the container so binary paths and symlinks match the container environment (skip if `/workspace/.venv` is already set up):

**Fish:**
```fish
docker run -it --rm -v "$PWD:/workspace" -u node -w /workspace hackathon-claude bash -c "python3 -m venv .venv && .venv/bin/pip install --upgrade pip -r requirements.txt"
```

**Bash:**
```bash
docker run -it --rm -v "$(pwd):/workspace" -u node -w /workspace hackathon-claude bash -c "python3 -m venv .venv && .venv/bin/pip install --upgrade pip -r requirements.txt"
```

### 3. Launch Claude Code

Start Claude Code with `.venv/bin` prepended to `PATH`:

**Fish:**
```fish
docker run -it --rm -v "$PWD:/workspace" -u node -w /workspace -e PATH="/workspace/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" hackathon-claude claude
```

**Bash:**
```bash
docker run -it --rm -v "$(pwd):/workspace" -u node -w /workspace -e PATH="/workspace/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" hackathon-claude claude
```
