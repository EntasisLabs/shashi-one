# Shashi One 9B

**Intelligence for the computer you already own.**

Run a text-only derivative of Qwen3.5-9B with a native executable and a 2.98 GB model file. Once installed, local chat, terminal prompts and the OpenAI-style API run offline. No Python installation is required.

**V11 · Native RC2 · Private release candidate.** macOS uses a local Developer ID signature with no secure timestamp or notarization. Windows is unsigned. Distribution remains under review.

## Choose your build

| Platform | Tested hardware | Input and output limits |
|---|---|---|
| macOS · Metal | Apple M4, 16 GB | 131,072 input + 8,192 output |
| Linux · CPU | Ryzen 5 7640HS | 4,096 input + 1,024 output |
| Linux · ROCm hybrid | Radeon 760M + Ryzen 5 7640HS | 4,096 input + 1,024 output |
| Windows · CUDA | RTX 2060, 6 GB | 1,024 shared positions |

The chat template counts toward input. On CUDA, input plus requested output minus one must fit in 1,024 positions. Read the [hardware requirements and runtime guide](native/README.md) before downloading. Only the listed machines have been tested. The full Metal capacity check used a synthetic log and a repetitive reply on the earlier native candidate. Long prompts can take tens of minutes.

## Install the candidate

Reviewers with draft access can download the platform ZIP and both model parts from [Releases](https://github.com/EntasisLabs/shashi-one/releases) into an empty folder. For a full package audit, download all ten attached assets and run `bash release/verify.sh /path/to/folder` from the repository using Bash, OpenSSL with CMS support, shasum and unzip. The script verifies the pinned signing certificate, signed checksums, ZIPs, source and reassembled model. Use a trusted checkout for the verifier.

### Mac or Linux

From this repository, point the installer at the downloaded files. It verifies the selected package and both model parts, joins the parts and installs into your user account. Existing installations are preserved.

```sh
bash release/install.sh /path/to/folder
"$HOME/.local/bin/shashi" serve
```

For Radeon, make the directory containing `libamdhip64.so.7` available to the dynamic loader before installing and running. Then use `bash release/install.sh /path/to/folder rocm` and `"$HOME/.local/bin/shashi" --backend rocm serve`.

### Windows

Verify the files against the signed checksums first. From the downloads directory in Command Prompt, unpack the CUDA ZIP in a new folder and join the parts in order.

```bat
mkdir shashi-rc2
tar -xf shashi-v11-windows-x86_64-cuda.zip -C shashi-rc2
copy /b shashi-one-v11.shashi.part1+shashi-one-v11.shashi.part2 shashi-rc2\shashi-one-v11.shashi
cd shashi-rc2
shashi.exe verify
shashi.exe serve
```

Open [local chat](http://127.0.0.1:8787/) after startup. The server binds to loopback and has no authentication. Keep it local.

## Release process

The manual [distribution workflow](.github/workflows/distribute.yml) works only on the private repository's main branch. Run **prepare** to create a draft tied to the current commit. Upload the files listed in [SHA256SUMS](release/SHA256SUMS) plus the checksum file and its detached CMS signature. Run **verify** to download the draft, compare it to the reviewed files and update the draft notes. The workflow never publishes. Re-running verification leaves the release in draft mode.

The [runtime](LICENSE) is MIT licensed. See [model terms](native/MODEL-LICENSE), [modification notice](native/MODEL-NOTICE) and [dependency notices](native/THIRD_PARTY_NOTICES.txt).
