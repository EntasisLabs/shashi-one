# Shashi One 9B · Public preview

**Intelligence for the computer you already own.**

Run V11 locally with one executable and one model file. The Rust engine includes a chat page, a terminal client and a small OpenAI-style API. Generation runs offline with no Python installation. This preview supports local text chat. Check important answers.

## Try it

Choose the build for your machine. Put `shashi-one-v11.shashi` next to the executable. On a Mac or Linux machine, start in that folder.

```sh
./shashi verify
./shashi serve
```

Open [local chat](http://127.0.0.1:8787/). Press Ctrl-C in the terminal to stop. In Windows PowerShell, use `.\shashi.exe verify` and `.\shashi.exe serve`. For Radeon, use the ROCm build and start it with `./shashi --backend rocm serve`.

The sidecar is 2,980,512,525 bytes and includes the text weights, vocabulary, tokenizer, predictor and V11 adapter. The executable verifies all 41 components using an embedded index. The SHA-256 of the sidecar is `603b1eadb0c33833812cf5b1871aa9fc7262ee544f268c9eacef313574813240`. The engine also accepts a directory containing the original 41 V11 files. Specify a path with `--model PATH` before the command or set `SHASHI_MODEL`. The command-line option takes precedence.

## Tested hardware

| Build | Device | Formatted prompt | Requested reply |
|---|---|---:|---:|
| macOS arm64 · Metal | M4 with 16 GB unified memory | 131,072 | 8,192 |
| Linux x86-64 · CPU | Ryzen 5 7640HS | 4,096 | 1,024 |
| Linux x86-64 · ROCm | Radeon 760M with Ryzen 5 7640HS | 4,096 | 1,024 |
| Windows x64 · CUDA | RTX 2060 with 6 GB | 1,024 positions shared | see below |

These are software limits. Formatting and the complete conversation count toward the prompt. On CUDA, prompt tokens plus requested reply tokens minus one must fit in 1,024 positions. A high token limit does not guarantee accurate retrieval, coherent output or low latency. Available memory, free disk for swap, and prompt length affect what fits and how long it takes. Model size on disk is only part of runtime memory use.

- **Metal** uses the system GPU frameworks. The default attention cache is BF16.
- **Linux CPU** targets Zen 4 with AVX-512 BF16, VNNI, BW and DQ. The tested builds use glibc 2.34 or newer, libstdc++ with GLIBCXX_3.4.21 and libgomp.so.1. The default is up to six OpenMP workers. Set `OMP_NUM_THREADS` to override it.
- **ROCm** uses the CPU verifier and offloads selected prompt and draft operations to the integrated GPU. This build targets gfx1103 and needs `libamdhip64.so.7` on the library search path even for CPU mode. Use the CPU-only build on systems without ROCm.
- **CUDA** requires compute capability 7.5 on device zero, at least 4,100 MiB free VRAM and an NVIDIA driver. The test machine used driver 621.47. The executable embeds the GPU program and reuses CUDA graphs for repeated operations. It needs no CUDA toolkit at runtime. Cache storage is FP32.

`--backend auto` selects Metal on macOS, CPU on Linux and CUDA on Windows. You can request `metal`, `cpu`, `rocm` or `cuda` explicitly on the corresponding platform. Different numerical kernels can produce different answers.

## Choose how long to think

Chat and the CLI default to **Think**. Shashi generates up to 704 private tokens and reads the expanded prompt again before answering. This can take a minute or longer. Only the final reply appears. Choose **Direct** for speed or **Deep** on Metal for up to 2,048 thinking tokens. Stop cancels the current request. New chat clears the thread.

The reply limit is separate. The first pass uses space inside the formatted prompt limit for the second pass, including up to three separator tokens. Automatic mode reduces its budget to fit and switches to Direct if no space remains. An explicit budget that will not fit returns an error before generation. Use Direct near the full context limit. On Metal the ceiling is experimental and very long prompts can take tens of minutes.

## Ask from a terminal

```sh
./shashi ask "Name a primary color." --direct
./shashi ask "What makes a good unit test?" --thinking 256 --max-tokens 96 --json
./shashi --serial ask "Write a two-line poem about rain."
./shashi --engram ask - < question.txt
./shashi --model /path/to/shashi-one-v11.shashi verify
```

Use --thinking N after the prompt to set a budget. Zero is equivalent to --direct. Both passes use greedy decoding. It drafts tokens and verifies them by default. Choose at most one alternate policy before the command.

- `--serial` disables drafting. Use `--backend cpu --serial` as the reference for both Linux builds.
- `--lookup` also drafts from repeated text.
- `--engram` adapts drafts using feedback within a request. The model weights stay fixed. No learned state is saved between requests.

With `--json`, the CLI returns the answer, final token IDs, finish reason, timings and draft statistics. The thinking object reports the budget, generated token count including speculative overshoot within that budget, whether the closing marker appeared and first-pass times. Other timings and draft statistics describe the answer pass. The server reports text and token counts. Reported decode speed excludes the first token. Use the server to avoid loading the model again for each request.

### Long documents on Metal

```sh
./shashi --kv geo4 ask - --max-tokens 256 --json < question.txt
```

The experimental `geo8` and `geo4` modes pack the middle of the history after processing prompts over 8,192 tokens when more than one reply token is requested. The initial 128 tokens, recent tail and generated reply stay in BF16. The packed formats are lossy and can change the answer. Use `--kv bf16` for a reference. All modes still need memory for BF16 prompt processing. Very long requests can take tens of minutes. Each request starts with an empty cache.

## Local API

```sh
./shashi serve --port 8787
```

From another terminal, send a request to the server.

```sh
curl -sS http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"shashi-one-v11","messages":[{"role":"user","content":"Explain recursion in one sentence."}],"temperature":0,"max_tokens":64}'
```

- `GET /health` reports readiness, backend and token limits. `GET /v1/models` lists the model.
- `POST /v1/chat/completions` accepts an optional system message followed by alternating user and assistant text ending in a user message. Include the full history. The sequence `<|` is reserved.
- Set either `max_tokens` or `max_completion_tokens`. The default is 128. The chat page requests 256. Set `temperature` to zero and `stream` to false or omit them. The endpoint rejects unsupported options. Tool calls, images, streaming and sampling are outside this preview.
- API calls default to Direct for compatibility. Add `"thinking_tokens":"auto"` for chat behavior, or an integer from zero through the platform output limit for a specific budget. The server validates available space. Set generous client timeouts for thinking.
- The reply limit applies to the final answer. Usage counts the original formatted prompt once and includes private tokens in `completion_tokens`, with their count in `completion_tokens_details.reasoning_tokens`. No private token IDs or reasoning text are returned. Add the two times in `timings.thinking` to the final prefill and decode times for total generation time.
- The server processes one generation at a time and can queue one more. Busy requests receive HTTP 503. The JSON body limit is 8 MiB. It binds to IPv4 loopback with no authentication and rejects cross-origin browser requests. Keep it on a trusted machine.

## Build and test

Use a current stable Rust toolchain and build on the destination platform from this directory. Cargo uses the checked-in lockfile. The default output is `target/release/shashi` or `target\release\shashi.exe`.

```sh
cargo build --release --locked
cargo test --release --locked
```

macOS builds require Apple command line developer tools. Linux builds use GCC with C++17, Zen 4 and OpenMP support. For the Radeon build add `--features rocm` to both commands and point `ROCM_PATH` at the ROCm SDK with hipcc if it lives outside `/opt/rocm`.

On Windows use an x64 MSVC developer prompt and the x86_64-pc-windows-msvc Rust toolchain. Use a trusted CUDA 12.9 SDK. The build reads `nvrtc64_120_0.dll` and `nvrtc-builtins64_129.dll` from the absolute directory in `SHASHI_NVRTC` or from `%CUDA_PATH%\bin`.

On Metal, run `cargo test --release --locked metal_ceiling -- --ignored` to exercise the last cache positions with synthetic data. This uses about 1 GB of temporary GPU buffers.

Two optional integration tests use Node 20+ as a client. Run `node tests/smoke.mjs 8787` with the server running. Stop the server before running the separate Metal retrieval check `node tests/retrieval.mjs ./target/release/shashi 8193 geo4` with the model beside the executable or selected via `SHASHI_MODEL`. The check places a key in the middle of a repetitive prompt and requests up to 8,192 reply tokens. It expects a short answer. The other supported input lengths are 32,768 and 131,072.

To exercise both limits together, use `node tests/retrieval.mjs ./target/release/shashi 131072 geo4 --fill`. This lengthy test asks for the key followed by a comma-separated count. It checks the number of generated tokens, key retrieval and counting separately. Natural early stopping can leave the output limit untested. This synthetic workload measures capacity and simple recall.

## Notices

The runtime uses the [MIT license](LICENSE). The V11 text model derives from Qwen3.5-9B. The model bundle's original notice is reproduced in [MODEL-NOTICE](MODEL-NOTICE). Its references to LICENSE and manifest.json correspond to [MODEL-LICENSE](MODEL-LICENSE) and the embedded [V11 index](v11.json) in this source tree. See [dependency notices](THIRD_PARTY_NOTICES.txt) and run `shashi licenses` to view the runtime and model terms.
