![Shashi One — Intelligence for the computer you already own.](site/readme.svg)

<p align="center">
  <strong>9B</strong> · 2.98 GB · Native Rust · Public Preview 1
</p>
<p align="center">
  <a href="#quick-start">Install</a> ·
  <a href="#windows-desktop">Windows desktop</a> ·
  <a href="#hardware">Hardware</a> ·
  <a href="#chat-and-terminal">Chat</a> ·
  <a href="#local-api">API</a> ·
  <a href="native/README.md">Guide</a>
</p>

**Shashi One V11** runs Qwen3.5-9B locally with one executable and a compressed, text-only model. Chat in your browser, ask questions in the terminal or connect a local app. It works offline without Python or a cloud account.

## Windows desktop

**[Shashi One Work · Windows x64 preview](https://github.com/EntasisLabs/shashi-one/releases/tag/v0.1.0-work-preview.1)** adds native streaming chat and read-only folder search with numbered sources. It uses the same 2.98 GB V11 model as the terminal release. The Windows executables and setup helper are unsigned. Tested on Windows 11 with an RTX 2060 using Vulkan. Intel Arc and AMD graphics are untested.

[Download the ZIP](https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-work-preview.1/shashi-work-windows-x64-vulkan.zip) · [Setup, checksums and example queries](release/windows-work.md)

## Quick start

[Check your hardware](#hardware) and allow **5 GB of free space**. The commands below install the [terminal and browser preview](https://github.com/EntasisLabs/shashi-one/releases/tag/v0.1.0-preview.1). Each installer downloads the runtime and model, verifies their checksums and starts local chat.

### Apple Silicon or Linux CPU

```sh
curl -fsSL https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-preview.1/install.sh | bash -s -- --start
```

Requires curl and unzip. [Review the installer](release/install.sh). The Mac build is locally signed with Developer ID, without a secure timestamp or Apple notarization.

<details>
<summary><strong>Linux · Radeon 760M</strong></summary>

Make sure the loader can find `libamdhip64.so.7` during installation and use. The GPU handles selected operations and the CPU verifies drafts.

```sh
curl -fsSL https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-preview.1/install.sh | bash -s -- --start rocm
```

</details>

<details>
<summary><strong>Windows · NVIDIA CUDA</strong></summary>

The Windows executable is unsigned. [Review the installer](release/install.ps1) before running this command in PowerShell.

```powershell
& ([scriptblock]::Create((New-Object Net.WebClient).DownloadString('https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-preview.1/install.ps1'))) -Start
```

</details>

**Open [local chat](http://127.0.0.1:8787/)** when the server is ready. Keep the terminal open while you chat. Press `Ctrl+C` to stop.

<details>
<summary><strong>Restart offline</strong></summary>

On Mac or Linux, run `shashi serve` if `~/.local/bin` is on your PATH. Otherwise use the full command for your platform.

| Platform | Start the server |
| --- | --- |
| Apple Silicon or Linux CPU | `~/.local/bin/shashi serve` |
| Linux Radeon | `~/.local/bin/shashi --backend rocm serve` |
| Windows PowerShell | `& "$env:LOCALAPPDATA\ShashiOne\v11-preview1\shashi.exe" serve` |

</details>

## Hardware

| Backend | Tested on | Token limits |
| --- | --- | --- |
| **Metal** | Apple M4 · 16 GB | 131,072 input + 8,192 output |
| **Linux CPU** | Ryzen 5 7640HS | 4,096 input + 1,024 output |
| **Linux ROCm** | Radeon 760M + Ryzen 5 7640HS | 4,096 input + 1,024 output |
| **Windows Vulkan** · [Work preview](release/windows-work.md) | RTX 2060 · 6 GB | 16,384 input + 8,192 output · experimental |
| **Windows CUDA** | RTX 2060 · 6 GB | 1,024 shared positions |

Only these systems were tested. Both Linux builds require a compatible Zen 4 CPU with AVX-512 and OpenMP. CUDA requires compute capability 7.5 on device zero and at least 4,100 MiB of free VRAM. [Full hardware requirements](native/README.md#tested-hardware)

> **128K on Mac is experimental.** Long prompts can take tens of minutes. The full capacity test used synthetic data on an earlier build. The formatted conversation and thinking tokens take up prompt space. On CUDA, input plus requested output minus one must fit within 1,024 positions.

## Chat and terminal

| Mode | When to use it | Thinking budget |
| --- | --- | --- |
| **Direct** | Quick questions and long documents | Off |
| **Think** · default | Everyday questions that need a few steps | Up to 704 tokens |
| **Deep** · Mac | Harder questions when you can wait | Up to 2,048 tokens |

Chat and `ask` show only the final answer. The automatic budget shrinks to fit the available context. You can also set a specific budget in the terminal.

```sh
shashi ask "What is the capital of France?" --direct
shashi ask "Compare two ways to handle a slow database query." --thinking 512
```

## Local API

Connect an OpenAI-style text client to the running server.

| Setting | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:8787/v1` |
| Model | `shashi-one-v11` |
| Temperature | `0` |
| Streaming | Off |
| Thinking | Direct by default. Send `"thinking_tokens":"auto"` to enable it. |

Include the full conversation with each request. The server has no authentication. Keep it on loopback. [Example request and API limits](native/README.md#local-api)

## Manual installation and verification

These steps cover the [original terminal and browser release](https://github.com/EntasisLabs/shashi-one/releases/tag/v0.1.0-preview.1). The [Windows desktop preview](release/windows-work.md) has its own checksum and setup helper.

<details>
<summary><strong>Install from downloaded files</strong></summary>

Download your platform ZIP and both numbered model parts from [Public Preview 1](https://github.com/EntasisLabs/shashi-one/releases/tag/v0.1.0-preview.1) into an empty folder. From a trusted checkout of the matching version, run the command for your platform. The installers preserve existing installations.

| Platform | Command |
| --- | --- |
| Apple Silicon or Linux CPU | `bash release/install.sh /path/to/folder` |
| Linux Radeon | `bash release/install.sh /path/to/folder rocm` |
| Windows PowerShell, if local policy permits | `.\release\install.ps1 -Source C:\Downloads` |

</details>

<details>
<summary><strong>Verify the complete release</strong></summary>

Download all eleven attached assets. From a clean checkout of the matching version, run the following command with Bash, OpenSSL with CMS support, shasum and unzip installed.

```sh
bash release/verify.sh /path/to/folder
```

The verifier checks the pinned signing certificate, detached signature, checksums, ZIPs, reassembled model and source. Keep build output outside the native source directory for this check.

</details>

---

[MIT runtime](LICENSE) · [Apache 2.0 model](native/MODEL-LICENSE) · [Qwen3.5-9B modification notice](native/MODEL-NOTICE) · [Dependency notices](native/THIRD_PARTY_NOTICES.txt)
