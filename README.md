# Shashi One 9B

**Intelligence for the computer you already own.**

Run a text-only derivative of Qwen3.5-9B offline with a native Rust executable and a 2.98 GB model file. Use local chat, a terminal or an OpenAI-style API. No Python, cloud account or hosted inference service is needed.

## Public preview · V11

Choose a tested platform below. The one-line installers require a published preview release. They download the runtime and two model parts, verify their SHA-256 digests, check all 41 model components and start the local server. Allow 5 GB free during setup. Open [local chat](http://127.0.0.1:8787/) when ready. Keep the terminal open and press Ctrl+C to stop.

| Build | Tested hardware | Formatted prompt and reply limits |
|---|---|---|
| Metal | Apple M4, 16 GB | 131,072 input + 8,192 output |
| Linux CPU | Ryzen 5 7640HS | 4,096 input + 1,024 output |
| Linux ROCm hybrid | Radeon 760M + Ryzen 5 7640HS | 4,096 input + 1,024 output |
| Windows CUDA | RTX 2060, 6 GB | 1,024 combined positions |

Only the listed systems were tested. See the [hardware guide](native/README.md#tested-hardware) first. The 128K Metal limit is experimental. Long prompts can take tens of minutes and the full capacity test used synthetic data on an earlier build. On CUDA, input plus requested output minus one must fit in 1,024 positions. Thinking uses additional prompt space.

### Apple Silicon or Linux CPU

Review the [installer](release/install.sh) before running. The Mac binary has a local Developer ID signature with no secure timestamp or Apple notarization. Linux requires a compatible Zen 4 CPU with AVX-512 and OpenMP. Both platforms need curl and unzip.

```sh
curl -fsSL https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-preview.1/install.sh | bash -s -- --start
```

### Linux Radeon 760M

Make the directory containing `libamdhip64.so.7` available on the loader path during installation and use. The CPU verifies drafts.

```sh
curl -fsSL https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-preview.1/install.sh | bash -s -- --start rocm
```

### Windows PowerShell

The CUDA binary is unsigned. Review the [PowerShell installer](release/install.ps1) first. This build requires device zero to have compute capability 7.5 and at least 4,100 MiB free VRAM.

```powershell
& ([scriptblock]::Create((New-Object Net.WebClient).DownloadString('https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-preview.1/install.ps1'))) -Start
```

### Run offline

Restart with `shashi serve` if `~/.local/bin` is on PATH, otherwise use `~/.local/bin/shashi serve`. For Radeon use `~/.local/bin/shashi --backend rocm serve`. On Windows run `& "$env:LOCALAPPDATA\ShashiOne\v11-preview1\shashi.exe" serve` in PowerShell.

Chat and `ask` use **Think** by default, with up to 704 private tokens. Select **Direct** for faster replies or **Deep** on Mac for up to 2,048 thinking tokens. Automatic budgets shrink to fit the prompt. For long inputs and short factual answers try Direct first.

```sh
shashi ask "What is the capital of France?" --direct
shashi ask "Compare two ways to handle a slow database query." --thinking 512
```

The API listens on `http://127.0.0.1:8787/v1` with model `shashi-one-v11`. Use temperature zero and disable streaming. API requests default to Direct. Add `"thinking_tokens":"auto"` to enable thinking. Include the full conversation each time. The server has no authentication and must stay on loopback. See the [API example and limits](native/README.md#local-api).

## Manual installation and verification

Download the platform ZIP and both numbered model parts from [Releases](https://github.com/EntasisLabs/shashi-one/releases) into an empty folder. From a trusted source checkout for this version, run `bash release/install.sh /path/to/folder` on Mac or Linux. Append `rocm` for Radeon. On Windows use `.\release\install.ps1 -Source C:\Downloads` if local policy permits. The installers preserve existing installations.

For a complete release audit, download all eleven attached assets and run `bash release/verify.sh /path/to/folder` from a clean matching checkout using Bash, OpenSSL with CMS support, shasum and unzip. The script verifies the pinned signing certificate, detached signature, checksums, ZIPs, reassembled model and source. Build outside the native source directory or use a separate clean checkout for this check.

The [runtime](LICENSE) is MIT licensed. The model derives from Qwen3.5-9B under [Apache 2.0](native/MODEL-LICENSE). See the [modification notice](native/MODEL-NOTICE) and [dependency notices](native/THIRD_PARTY_NOTICES.txt).
