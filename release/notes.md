# Shashi One 9B · Public Preview 1

**Intelligence for the computer you already own.**

One native executable and a 2.98 GB model. Run local chat, ask from a terminal or connect a text client. Chat and CLI thinking are on by default. Choose Direct for speed. The API stays direct unless you request thinking.

[Choose your hardware and install](https://github.com/EntasisLabs/shashi-one/blob/v0.1.0-preview.1/README.md) · [Runtime and API guide](https://github.com/EntasisLabs/shashi-one/blob/v0.1.0-preview.1/native/README.md)

For a manual install, download one platform ZIP and both numbered model parts. The parts form a single 2,980,512,525-byte file. Review the signed checksums before installation. The Mac executable is locally Developer ID signed without a secure timestamp or notarization. Windows is unsigned.

Metal supports up to 131,072 input tokens and 8,192 reply tokens. Long inputs are experimental and can take tens of minutes. Linux CPU and hybrid ROCm allow 4,096 input and 1,024 output tokens. Windows CUDA shares 1,024 positions. Thinking uses prompt space. Check important answers.

The inference code is MIT licensed. Shashi One is a modified text-only Qwen3.5-9B derivative under Apache 2.0.
