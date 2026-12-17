# Pi Docker

Run the [Pi coding agent](https://pi.dev/) inside a Docker container while hosting local language models on your own machine through [llama.cpp](https://github.com/ggml-org/llama.cpp).

This setup was designed for local agentic coding on consumer hardware, specifically Qwen4-35B-A3B on an Apple M5 MacBook Pro with 24 GB of unified memory. Pi runs in an isolated container, while llama.cpp runs natively on macOS to take advantage of Apple Silicon's Metal GPU acceleration.

For more background on the model, quantization choices, inference settings, and benchmark results, see my Medium article: [Running Qwen 4 Locally on a 24 GB MacBook Pro](https://medium.com/@jenson.choi/running-qwen-4-locally-on-a-24gb-macbook-pro-9b62214a0859).

## Architecture

```mermaid
flowchart LR
    subgraph Host["Host machine (macOS)"]
        Project["Project directory"]
        Config["~/pi-docker/agent"]
        Server["llama.cpp server\nPort 9931"]
        Model["Qwen4 GGUF"]
        subgraph Docker["Docker container: pi-sandbox"]
            Pi["Pi coding agent"]
            Workspace["/workspace"]
            State["/root/.pi/agent"]
        end
        Pi -->|"OpenAI-compatible API"| Server
        Server --> Model
        Project <-->|"Bind mount"| Workspace
        Config <-->|"Bind mount"| State
        Pi --> Workspace
        Pi --> State
    end
```

Pi communicates with the inference server through `http://host.docker.internal:9931/v1`. Model inference stays on the host; the model weights and GPU are not mounted into the container.

## Prerequisites

- macOS with Apple Silicon (the instructions below target this environment).
- [Docker Desktop](https://www.docker.com/products/docker-desktop/), installed and running.
- Git.
- [Homebrew](https://brew.sh/), for installing build dependencies.
- Xcode Command Line Tools and CMake, if building llama.cpp from source.
- Sufficient unified memory and SSD space for the selected GGUF quantization, including model shards and the SSD-backed embedding table.

You do not need Node.js or Pi installed on the host: the Docker image installs them for you.

## 1. Clone this repository

```bash
git clone https://github.com/JensonChoi/pi-docker.git "$HOME/pi-docker"
cd "$HOME/pi-docker"
```

The launcher expects the repository's agent directory at `$HOME/pi-docker/agent`. If you clone into a different location, update the second bind mount in `run-pi` to point to the actual directory.

Repository layout:

```text
pi-docker/
├── Dockerfile.pi
├── run-pi
└── agent/
    └── models.json
```

## 2. Build the Pi Docker image

Make sure Docker Desktop is running:

```bash
docker info
```

From the repository root, run:

```bash
docker build -f Dockerfile.pi -t pi-sandbox .
chmod +x run-pi
```

The Dockerfile uses Node.js 24 on Debian Bookworm and installs:

- The Pi coding agent (`@earendil-works/pi-coding-agent`).
- Bash, Git, curl, jq, Python 3, ripgrep, and CA certificates.

The image's working directory is `/workspace`, and its entrypoint is `pi`.

To check that the image was built successfully:

```bash
docker run --rm pi-sandbox --version
```

## 3. Install llama.cpp

If you already have a compatible llama.cpp build, skip this step.

Install the build dependencies on macOS if they are not already installed:

```bash
xcode-select --install
brew install cmake
```

Clone and build llama.cpp separately from the Pi repository:

```bash
mkdir -p "$HOME/opensrc"
cd "$HOME/opensrc"

git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CUDA=OFF

cmake --build llama.cpp/build --config Release -j \
    --target llama-cli llama-server

./llama.cpp/build/bin/llama-server --version
```

Metal support is normally enabled by default when building for Apple Silicon. Use a recent llama.cpp revision with Qwen4 and its lazy-loading options supported. Record the commit hash for reproducibility:

```bash
git -C llama.cpp rev-parse HEAD
```

See the [llama.cpp project](https://github.com/ggml-org/llama.cpp) and [Unsloth's Qwen4 guide](https://unsloth.ai/docs/models/qwen4) for model-specific build and inference requirements.

## 4. Start the local inference server

This example uses Unsloth's [Qwen4-35B-A3B GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), specifically the 3-bit `UD-IQ3_XXS` quantization.

On my 24 GB MacBook Pro, this configuration allowed for a 131,072-token context window. Your memory requirements may differ depending on your machine, other running applications, and llama.cpp version.

### Memory considerations

Apple Silicon shares memory between the CPU and GPU. Start with the default GPU memory limit and a smaller context window if you have not tested your hardware before. On my machine, the original benchmark configuration required increasing the GPU wired-memory limit to 20 GB (20,480 MB):

```bash
# Inspect the current setting and record it before changing it.
sysctl iogpu.wired_limit_mb

# Optional: only if needed and appropriate for your hardware.
sudo sysctl iogpu.wired_limit_mb=20480
```

This raises a limit rather than reserving 20 GB exclusively for the GPU. A high limit can leave insufficient memory for macOS and Docker; monitor memory pressure in Activity Monitor, and restore the previous value if you changed it. This setting is macOS-specific and may not be available on every system.

### Launch the server

In a host terminal:

```bash
cd "$HOME/opensrc"

./llama.cpp/build/bin/llama-server \
    -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS \
    --load-mode mmap \
    --lazy-mode on \
    -ot per_layer_token_embd=CPU \
    --no-mmproj \
    --ctx-size 131072 \
    --parallel 1 \
    --batch-size 256 \
    --ubatch-size 64 \
    --temp 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.0 \
    --alias qwen4-35b-a3b \
    --host 127.0.0.1 \
    --port 9931
```

The first run downloads the model files. Leave the server running while using Pi.

| Option | Purpose |
| --- | --- |
| `-hf` | Downloads and loads the specified Hugging Face GGUF quantization. |
| `--load-mode mmap`, `--lazy-mode on`, `-ot per_layer_token_embd=CPU` | Combined settings for on-demand loading of Qwen4's embedding table rather than keeping it all resident in GPU memory. |
| `--no-mmproj` | Disables the vision projector for text-only inference. |
| `--ctx-size 131072` | Sets the context capacity to 131,072 tokens. |
| `--parallel 1` | Uses one inference slot. |
| `--batch-size 256`, `--ubatch-size 64` | Control logical and physical batch sizes for inference. |
| `--temp`, `--top-p`, `--top-k`, `--min-p` | Sampling settings for thinking mode. |
| `--alias qwen4-35b-a3b` | Sets the model ID to match the supplied Pi configuration. |
| `--host 127.0.0.1` | Binds the API to loopback on the host. |
| `--port 9931` | Matches the port in the Pi configuration. |

The alias explicitly aligns the server's advertised model ID with `agent/models.json`.

### Verify the server

In a separate host terminal:

```bash
curl -fsS http://127.0.0.1:9931/v1/models
```

The response should advertise the model ID `qwen4-35b-a3b`. Then check connectivity from inside Docker:

```bash
docker run --rm --entrypoint curl pi-sandbox \
    -fsS http://host.docker.internal:9931/v1/models
```

Both commands should succeed before proceeding. If the host test succeeds but the container test fails, see [Troubleshooting](#troubleshooting).

## 5. Configure Pi

The repository already contains `agent/models.json` with an OpenAI-compatible local provider:

```json
{
  "providers": {
    "local-llama": {
      "baseUrl": "http://host.docker.internal:9931/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4 35B-A3B (3-bit)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 131072,
          "maxTokens": 16384,
          "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
          },
          "compat": {
            "supportsDeveloperRole": false,
            "supportsReasoningEffort": true,
            "supportsStore": false,
            "maxTokensField": "max_tokens"
          }
        }
      ]
    }
  }
}
```

The launch script bind-mounts this directory into `/root/.pi/agent` inside the container, so Pi reads the configuration automatically.

- `baseUrl`: Docker Desktop's host address with the local server port and API prefix.
- `apiKey`: A placeholder for the example's unauthenticated local server. It is **not** an actual server password or an access-control mechanism.
- `contextWindow`: Must match the inference server's configured context capacity.
- `maxTokens`: The configured maximum output tokens per request; prompt and output must fit together within the available context.
- `cost`: Zero API charges for local inference (hardware and electricity costs still apply).
- `compat`: Adjusts how Pi constructs requests for the model's API.

For a different model, update the server launch command and edit `agent/models.json` to match its advertised model ID, endpoint, context capacity, output limit, and supported capabilities. See [Pi's custom model configuration documentation](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md).

## 6. Launch Pi from a project directory

The launcher mounts the **current working directory**, not the location of the script. Navigate to the project you want the agent to work on:

```bash
mkdir -p "$HOME/projects/pi-demo"
cd "$HOME/projects/pi-demo"

"$HOME/pi-docker/run-pi"
```

In Pi's interactive interface, enter `/model` and select **Qwen4 35B-A3B (3-bit)** from the `local-llama` provider.

Try a small task:

> Create a simple HTML page called index.html in the current directory with a heading and a button. Do not access any other directories.

The generated files will appear directly in your host project directory. Exit Pi with `Ctrl+C` or its exit command.

### Optional: add the launcher to your PATH

On macOS with zsh:

```bash
echo 'export PATH="$HOME/pi-docker:$PATH"' >> "$HOME/.zshrc"
source "$HOME/.zshrc"
```

You can then run the following from any project directory:

```bash
run-pi
```

## How the launcher works

`run-pi` uses the following Docker command:

```bash
docker run --rm -it \
  --name pi-sandbox \
  --mount type=bind,source="$PWD",target=/workspace \
  --mount type=bind,source="$HOME/pi-docker/agent",target=/root/.pi/agent \
  pi-sandbox "$@"
```

| Option | Purpose |
| --- | --- |
| `--rm` | Removes the container upon exit. |
| `-it` | Enables the interactive terminal. |
| `--name pi-sandbox` | Assigns a fixed name to the container. |
| Project bind mount | Makes the working project readable and writable inside the container. |
| Agent bind mount | Persists Pi's configuration and agent state across runs. |
| `"$@"` | Forwards additional arguments to Pi. |

Files created in the mounted directories persist on the host. Changes made elsewhere inside the container are lost when it exits. The fixed container name means only one instance of this launcher can run at a time without modifying the script.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Docker daemon is unavailable | Start Docker Desktop and retry `docker info`. |
| Bind source path does not exist | Clone the repository into `$HOME/pi-docker` or update the mount path in `run-pi`. |
| Permission denied when launching | Run `chmod +x "$HOME/pi-docker/run-pi"`. |
| Docker cannot find the image | Rebuild using `docker build -f Dockerfile.pi -t pi-sandbox .` from the repo root. |
| Cannot connect to llama.cpp | Confirm the server is running on port 9931 and run the two connectivity tests above. |
| Model is missing or rejected | Check `/v1/models`, the alias, and the model ID in `agent/models.json`; restart Pi after changes. |
| Out of memory or excessive swapping | Lower the context size and batch sizes, close unneeded applications, or use a smaller quantization. Update Pi's context window to match. |
| Unknown llama.cpp option | Check `llama-server --help` and use a revision supporting the Qwen4-specific options. |
| Context limit exceeded | Reduce the requested output length, compact the session, or start a new session. |
| Container name already exists | Run `docker ps -a --filter name=pi-sandbox` and identify the existing container. Exit it normally, or use `docker stop pi-sandbox` only if you intend to stop that session. |

### Host networking

Docker Desktop provides `host.docker.internal` so a container can reach services on its host. If the container connectivity test fails with the server bound to loopback, verify Docker Desktop networking and firewall settings. If your platform requires the server to listen on a non-loopback address, bind to a suitable private interface where possible and enable server authentication using llama.cpp's `--api-key` option, then configure the matching credential locally in Pi. Do not expose an unauthenticated endpoint to your LAN or the internet.

On native Linux Docker Engine, `host.docker.internal` is not necessarily defined by default. Adapting the launcher may require `--add-host=host.docker.internal:host-gateway`, an appropriate server listen address, and Linux-specific llama.cpp build instructions. The Apple Silicon launch command and GPU memory tuning above are not Linux instructions.

## Security considerations

Docker limits which host files the agent can access compared with running Pi directly on the host, but it is not a complete security boundary.

- The mounted project and agent directories are writable by Pi. Commit or back up important changes before starting a session.
- Only launch from a dedicated project directory; do not launch from your home directory or mount secrets.
- The container has network access by default. Local model inference does not mean all tool activity is offline.
- Agent state may include sessions, prompts, or authentication data. Do not commit generated files from `agent/`.

Consider creating a `.gitignore` before using the repository locally:

```gitignore
agent/*
!agent/models.json
.env
*.gguf
*.log
```

Keep only sanitized example model configuration in version control. If you add a real API key, do not store it in the tracked configuration; use Pi's supported credential mechanisms.

## Updating Pi

The Dockerfile installs the current package version at build time. To pull the latest base image and rebuild Pi:

```bash
cd "$HOME/pi-docker"
docker build --pull --no-cache -f Dockerfile.pi -t pi-sandbox .
docker run --rm pi-sandbox --version
```

For reproducible setups, consider pinning the Node.js base image and Pi package version in the Dockerfile, as well as the llama.cpp revision.

## Benchmark results

In my original agentic coding workload on an M5 MacBook Pro with 24 GB unified memory, this 3-bit Qwen4 setup achieved:

| Metric | Observed result |
| --- | --- |
| Configured context window | 131,072 tokens |
| Largest observed context occupancy without truncation | Over 116K tokens |
| Aggregate generation throughput | 31.5 tokens/s |
| Peak per-request generation throughput | 34 tokens/s |
| Inference requests completed | 66 |

These results are from one workload, not a guarantee of speed or coding quality on other hardware. See the [accompanying article](https://medium.com/@jenson.choi/running-qwen-4-locally-on-a-24gb-macbook-pro-9b62214a0859) for more details.

## References

- [Pi coding agent](https://pi.dev/)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [Unsloth's Qwen4 local inference guide](https://unsloth.ai/docs/models/qwen4)
- [Qwen4-35B-A3B GGUF weights](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- [Docker Desktop host connectivity](https://docs.docker.com/desktop/features/networking/)
