# Shashi One Work for Windows

Ask a question about a folder and open the passage behind the answer. Work Preview 1 pairs native streaming chat with a read-only workspace. Chat and local search work offline after setup. Optional Grapheme adapters can contact services you configure.

**Windows 11 x64 · Vulkan · unsigned preview.** Tested on an NVIDIA GeForce RTX 2060 with 6 GB of VRAM. Intel Arc and AMD graphics are untested. Use a current hardware Vulkan driver and follow your device's software policy.

[Download the Windows ZIP](https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-work-preview.1/shashi-work-windows-x64-vulkan.zip) · [Release notes](https://github.com/EntasisLabs/shashi-one/releases/tag/v0.1.0-work-preview.1) · [SHA256SUMS](https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-work-preview.1/SHA256SUMS)

## Set up once

1. Check the ZIP with `Get-FileHash .\shashi-work-windows-x64-vulkan.zip -Algorithm SHA256` in PowerShell. Compare it with the hash below.
2. Extract the entire ZIP into a new folder you control. Keep it separate from folders you plan to search.
3. Double-click **Get-Model.cmd**. Allow 6 GB free while it downloads and verifies the 2.98 GB V11 model from GitHub. Already have V11? Copy `shashi-one-v11.shashi` beside the app first. The helper will verify that copy without downloading it again.
4. Open **shashi-arc.exe**. To move offline, copy the entire prepared folder, including the model and **shashi-gr.exe**. No Python, CUDA toolkit or account is required.

| File | SHA-256 |
| --- | --- |
| Windows ZIP | `11237197e2ac851a78c85e1db40a2ffdc2c895e6942f4b4f0856066700c9aef8` |
| V11 model | `603b1eadb0c33833812cf5b1871aa9fc7262ee544f268c9eacef313574813240` |

## Try the included examples

Choose **Work / Read only**. These examples use synthetic data.

| Try | What to check |
| --- | --- |
| `/demo TEST-101 What was the confirmation code?` | Open **[1]** and look for **JX-814**. |
| **Choose folder** → **examples**, then `/find PX-683` | The matching line in `settlement.md` should appear without a model call. |
| `Read invoice.md and find the payment confirmation code for Junebug invoice 338.` | Follow the reference to the settlement. Check for **PX-683**. |
| `What is the issued permit number for Lakewood?` | The permit is pending. There is no issued number. |

Work starts each question fresh. It searches a bounded set of small UTF-8 files and offers up to six passages. It can miss files and misunderstand evidence. Check the numbered sources. Chat history is session-only by default. Work keeps its last result in memory until you disconnect or close the app.

**Adapters** run only when you explicitly request them. The ZIP includes a local SQLite demo and inactive examples for Grafana Loki and PostgreSQL. Read `README.txt` before adding tools. Use trusted scripts and approved read-only access. Keep secrets and personal data out of examples and bug reports. Live integrations were not tested.

## Check your GPU

Run these commands in PowerShell from the extracted folder.

```powershell
.\shashi-arc.exe probe
.\shashi-arc.exe verify
.\shashi-arc.exe ask "Explain a retry queue." --direct --max-tokens 128 --json
```

Look for 38 Vulkan pipelines and 41 verified model components. The engine allows up to 16,384 formatted input and 8,192 output tokens. Full-length use is experimental and may exceed GPU memory. Start small.

Engram proposes up to three tokens and V11 verifies each draft. Feedback lasts for one request. To compare with serial decoding, run `.\shashi-arc.exe --serial desktop`. If you report a problem, include Windows version, GPU, driver and a synthetic example.

This is a binary preview. GitHub's automatic source archives contain the original public runtime and documentation. They do not contain the Windows Work implementation. The ZIP includes runtime and dependency notices. V11 is a modified text-only Qwen3.5-9B model under Apache 2.0.
