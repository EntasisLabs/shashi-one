![Shashi One — Intelligence for the computer you already own.](site/readme.svg)

<p align="center"><strong>9B</strong> · 2.98 GB · Native Rust · Work Preview 2.1</p>
<p align="center"><a href="#choose-your-download">Downloads</a> · <a href="#set-up-once">Setup</a> · <a href="#hardware">Hardware</a> · <a href="#try-work">Examples</a> · <a href="#terminal-and-local-api">API</a></p>

**Shashi One Work** runs a 9B text model on your computer. Search a folder, ask a question and open the passage behind the answer. Switch to **New chat** for streaming conversation. Once the model is installed, chat and folder search work offline.

**Updating on Windows?** Preview 2.1 fixes an issue that could leave Shashi running with no visible window. Close Shashi, extract the new ZIP to a fresh folder and copy `shashi-one-v11.shashi` beside `shashi.exe`. Run `Get-Model.cmd` to check the existing model, then open `shashi.exe`. Mac and Linux packages are unchanged.

## Choose your download

[Work Preview 2.1](https://github.com/EntasisLabs/shashi-one/releases/tag/v0.2.1-work-preview.2) · [Checksums](https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/SHA256SUMS) · [Original terminal and browser installers](https://github.com/EntasisLabs/shashi-one/blob/v0.1.0-preview.1/README.md#quick-start)

The Windows builds are unsigned. The Mac app is locally signed with Developer ID without notarization or a secure timestamp. Follow your device’s software policy. The table lists hardware we tested. **Windows desktop startup on Intel Arc and AMD graphics remains unverified.**

| Download | Tested on | Input limit |
| --- | --- | --- |
| [Mac · Metal ↗](https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/shashi-work-macos-arm64-metal.zip) | M4 · 16 GB | 131,072 |
| [Linux · CPU ↗](https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/shashi-work-linux-x64-cpu.zip) | Ryzen 5 7640HS | 131,072 |
| [Linux · ROCm ↗](https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/shashi-work-linux-x64-rocm.zip) | Radeon 760M + Ryzen 5 7640HS | 131,072 |
| [Windows · CUDA ↗](https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/shashi-work-windows-x64-cuda.zip) | RTX 2060 · 6 GB | 32,768 shared¹ |
| [Windows · Vulkan ↗](https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/shashi-work-windows-x64-vulkan.zip) | RTX 2060 · 6 GB | 16,384 |

Each build allows up to 8,192 output tokens. Limits include formatting and thinking. Long requests are experimental and can take minutes to hours or exceed available memory. These ceilings are engine settings. Our release checks used short tasks.

¹ CUDA defaults to 32,768 shared positions. For up to 131,072 input tokens, run `.\shashi.exe --kv geo4 desktop` in PowerShell. Packing older context can change answers.

## Set up once

1. Download **one ZIP** and [SHA256SUMS](https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/SHA256SUMS). Check the ZIP hash before opening it. Extract the whole folder to a location you control, outside projects you plan to search.
2. Already have **shashi-one-v11.shashi**? Copy it into the extracted folder next to the setup helper. Otherwise allow **6 GB free** while the helper downloads and verifies the 2.98 GB V11 model from GitHub.
3. Follow the row for your platform. Keep the whole folder together for offline use.

| Platform | Get or verify V11 | Open Work |
| --- | --- | --- |
| Mac | `Get-Model.command` | **Shashi One Work.app** |
| Linux | `bash Get-Model.sh` | `./shashi` |
| Windows | `Get-Model.cmd` | **shashi.exe** |

<details>
<summary>Check a download</summary>

Compare the hash of your ZIP with its row in SHA256SUMS. On Windows, use `Get-FileHash .\NAME.zip -Algorithm SHA256` in PowerShell. On macOS, run `shasum -a 256 NAME.zip`. On Linux, run `sha256sum NAME.zip`. Replace NAME.zip with the downloaded filename.

The setup helper verifies both [public V11 model parts](https://github.com/EntasisLabs/shashi-one/releases/tag/v0.1.0-preview.1) and the assembled file. The model SHA-256 is `603b1eadb0c33833812cf5b1871aa9fc7262ee544f268c9eacef313574813240`. An existing mismatched file is left in place. If policy blocks the setup helper, prepare the folder on an approved computer and transfer it intact.

For a detached signature check with OpenSSL, use the [pinned certificate](https://github.com/EntasisLabs/shashi-one/blob/v0.2.1-work-preview.2/release/developer-id.pem) from a trusted checkout and download [SHA256SUMS.cms](https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/SHA256SUMS.cms) next to SHA256SUMS. This checks the manifest against that certificate. Windows binaries are unsigned.

```sh
openssl cms -verify -binary -inform DER -content SHA256SUMS -in SHA256SUMS.cms -nointern -certfile release/developer-id.pem -noverify -out /dev/null
```

</details>

## Hardware

- **Mac · Metal** — Apple Silicon. Developer ID signed locally without a secure timestamp or Apple notarization. The download helper is a shell script.
- **Linux · CPU** — x86-64 with Zen 4 AVX-512 BF16, VNNI, BW and DQ. Requires glibc 2.39+, GTK 3, libstdc++, libgomp and OpenSSL 3.
- **Linux · ROCm** — Same Linux CPU and library requirements, plus Radeon gfx1103 and libamdhip64.so.7 on the loader path. The CPU verifies drafts.
- **Windows · CUDA** — Unsigned. Windows 11 x64 with an NVIDIA driver and compute capability 7.5 on device zero. Close other GPU apps to free memory.
- **Windows · Vulkan** — Unsigned. Windows 11 x64 with a hardware Vulkan driver. Desktop startup on Intel Arc and AMD graphics remains unverified.

Linux desktop mode requires a graphical session. A headless machine can run the CLI and local server with the shared libraries installed. For the Radeon build, make sure ROCm is visible to the loader before launching. For the Windows RTX 2060, start with CUDA. Windows Vulkan uses a BF16-rounded cache and accepts only `--kv bf16`. The Windows Geo4 option is exclusive to CUDA.

## Try Work

Start with the synthetic examples. Click **Work / Read only** if you're in Chat.

| Try | What to check |
| --- | --- |
| `/sampledb CASE-337` | The in-memory database returns **Orchid**. |
| `/demo TEST-101 What was the confirmation code?` | Open **[1]** and check **JX-814**. |
| **Choose folder** → **examples**, then `/find PX-683` | Literal search returns a line from `settlement.md`. |
| `Read invoice.md and find the payment confirmation code for Junebug invoice 338.` | Check **PX-683** against the linked settlement. |
| `What is the issued permit number for Lakewood?` | The permit is pending. The model should decline to give a number. |

Each Work question starts fresh. Work scans up to 512 small UTF-8 files and offers up to six passages. It can miss files or misinterpret results. Check the cited text. Disconnect to clear the current workspace. Chat history stays in memory by default.

Only explicit user commands can invoke Grapheme adapters. The bundled examples use synthetic data. Templates for Grafana Loki and PostgreSQL are inactive and untested against live services. Review **README.txt** before configuring adapters. They can contact external services. Keep credentials out of scripts and use dedicated read-only access. Choose trusted folders without sensitive data.

## Terminal and local API

Use the executable from your extracted folder. On Linux it is `./shashi`, on Windows it is `.\shashi.exe`, and on macOS it is `"./Shashi One Work.app/Contents/MacOS/shashi"`. Append one of these commands.

| Command | Result |
| --- | --- |
| `verify` | Check all 41 model components. |
| `work examples "/find PX-683"` | Search a folder without model inference. |
| `ask "Explain a retry queue." --direct` | Get a quick answer. Omit `--direct` for thinking. |
| `serve` | Start browser chat and the local text API. |

Open [local chat](http://127.0.0.1:8787/) after starting the server. Use `http://127.0.0.1:8787/v1` and model ID `shashi-one-v11` in a compatible client. The API uses temperature 0 and Direct by default. It lacks authentication, streaming and tool calls. Keep it on loopback. Press Ctrl+C to stop.

## What we checked

We verified the Windows fix on both Vulkan and CUDA on an RTX 2060. We checked that each window became visible and displayed its first frame. The Mac and Linux packages are identical to the tested Preview 2 builds. We checked component integrity, direct answers, SQLite lookup, literal search, a rejected tool argument, two answers with citations and one missing permit. These small synthetic checks establish basic functionality. They do not measure broad accuracy or certify a particular workplace use.

Work Preview 2.1 ships as **binary packages**. The source in this repository and GitHub’s automatic source archives cover the earlier terminal runtime. They do not include the Work implementation. The model is a modified text-only Qwen3.5-9B derivative. Each ZIP includes notices for its dependencies.

[MIT runtime](LICENSE) · [Apache 2.0 model](native/MODEL-LICENSE) · [Qwen modification notice](native/MODEL-NOTICE) · [Original runtime guide](native/README.md)
