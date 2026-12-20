#[cfg(target_os = "macos")]
#[path = "metal/context.rs"]
mod context;
#[cfg(not(target_os = "macos"))]
#[path = "host.rs"]
mod context;
mod platform;
use context::{Mode, BODY, MAX_OUTPUT};
mod archive;
mod engine;
mod engram;
#[cfg_attr(target_os = "macos", path = "metal/gpu.rs")]
#[cfg_attr(target_os = "linux", path = "linux/gpu.rs")]
#[cfg_attr(windows, path = "cuda/gpu.rs")]
mod gpu;
mod server;
#[cfg_attr(target_os = "macos", path = "metal/weights.rs")]
#[cfg_attr(target_os = "linux", path = "linux/weights.rs")]
#[cfg_attr(windows, path = "cuda/weights.rs")]
mod weights;

use archive::{check, Bundle, Result};
use engine::Engine;
use serde_json::{json, Value};
use std::{
    env,
    io::Read,
    path::{Path, PathBuf},
    time::Instant,
};

const USAGE: &str = "Shashi One 9B · Public preview · local text

  shashi [--serial|--lookup|--engram] serve [--port 8787]                 Local chat and OpenAI-style API
  shashi [--serial|--lookup|--engram] ask 'your question' [--max-tokens 128] [--thinking N|--direct] [--json]
  shashi [--serial|--lookup|--engram] ask -                              Read a prompt from stdin
  shashi verify                             Check all 41 components
  shashi licenses                           Show model and runtime notices

Chat and ask think for up to 704 tokens by default, reduced to fit.
Use --direct for faster answers or --thinking N to set the budget.
API requests use direct mode unless thinking_tokens is supplied.
Speculation is on by default. --lookup also drafts from repeated text.
--serial disables drafting. --engram uses request-local adaptive drafting.

Keep shashi-one-v11.shashi beside the binary, or specify --model PATH
before the command. Accepts a V11 folder too.
Use --backend auto|metal|cpu|rocm|cuda and --kv bf16|geo8|geo4 before the command.
Geometric modes are lossy, Metal-only and activate above 8,192 input tokens for multi-token replies.";
const MODEL: &str = "shashi-one-v11";
fn format_chat(messages: &Value) -> Result<String> {
    let list = messages.as_array().ok_or("expected a messages array")?;
    check(!list.is_empty(), "empty messages")?;
    let mut out = String::new();
    let mut expected = "user";
    for (i, m) in list.iter().enumerate() {
        let role = m["role"].as_str().ok_or("expected message role")?;
        let text = m["content"]
            .as_str()
            .ok_or("only text content is supported")?;
        check(
            !text.trim().is_empty() && !text.contains("<|"),
            "empty message or reserved token",
        )?;
        if role == expected {
            expected = if role == "user" { "assistant" } else { "user" };
        } else {
            check(
                i == 0 && role == "system",
                "use optional system, then alternating user and assistant messages",
            )?;
        }
        out.push_str(&format!("<|im_start|>{role}\n{text}<|im_end|>\n"));
    }
    check(
        expected == "assistant",
        "last message must be a user message",
    )?;
    out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    Ok(out)
}

fn load(path: &Path) -> Result<Engine> {
    let start = Instant::now();
    eprintln!("Loading Shashi One · {}", platform::backend());
    let b = Bundle::open(path)?;
    let m = Engine::new(&b)?;
    eprintln!(
        "Loaded in {:.1}s · native preview",
        start.elapsed().as_secs_f64()
    );
    eprintln!("Runtime buffers {:.2} MB", gpu::allocated() as f64 / 1e6);
    Ok(m)
}
fn main() {
    if let Err(e) = run() {
        eprintln!("shashi: {e}");
        std::process::exit(1)
    }
}
fn run() -> Result<()> {
    let mut args = env::args().skip(1).peekable();
    let mut model_path = env::var_os("SHASHI_MODEL").map(PathBuf::from);
    let (mut serial, mut lookup, mut engram) = (false, false, false);
    let mut kv = Mode::Bf16;
    while let Some(arg) = args.peek().map(String::as_str) {
        match arg {
            "--backend" => {
                args.next();
                let backend = args.next().ok_or("expected backend")?;
                platform::select(&backend)?;
            }
            "--kv" => {
                args.next();
                kv = Mode::parse(&args.next().ok_or("expected cache format")?)?;
            }
            "--model" => {
                args.next();
                model_path = Some(PathBuf::from(args.next().ok_or("expected model path")?));
            }
            "--serial" => {
                args.next();
                serial = true;
            }
            "--lookup" => {
                args.next();
                lookup = true;
            }
            "--engram" => {
                args.next();
                engram = true;
            }
            _ => break,
        }
    }
    check(
        serial as usize + lookup as usize + engram as usize <= 1,
        "choose at most one draft policy",
    )?;
    check(
        cfg!(target_os = "macos") || kv == Mode::Bf16,
        "geometric cache requires Metal",
    )?;
    check(
        !(platform::backend() == "rocm" && serial),
        "use --backend cpu --serial for a Linux reference",
    )?;
    let path = if let Some(p) = model_path {
        p
    } else {
        env::current_exe()?
            .canonicalize()?
            .with_file_name("shashi-one-v11.shashi")
    };
    let cmd = args.next().unwrap_or_default();
    match cmd.as_str() {
        "help" | "" | "--help" | "-h" => println!("{USAGE}\n{}", platform::LIMITS),
        "licenses" => println!(
            "{}\n{}\n{}",
            include_str!("../LICENSE"),
            include_str!("../MODEL-NOTICE"),
            include_str!("../MODEL-LICENSE")
        ),
        "ask" | "serve" | "verify" => {
            if !path.exists() {
                return Err(format!("model not found at {}. Place shashi-one-v11.shashi beside shashi or use --model PATH.",path.display()).into());
            }
            match cmd.as_str() {
                "verify" => {
                    check(args.next().is_none(), "unexpected option")?;
                    Bundle::open(&path)?.verify()?;
                }
                "serve" => {
                    let port = match args.next().as_deref() {
                        None => 8787,
                        Some("--port") => args.next().ok_or("expected port")?.parse::<u16>()?,
                        _ => return Err("usage: shashi serve [--port PORT]".into()),
                    };
                    check(
                        port > 0 && args.next().is_none(),
                        "invalid port or arguments",
                    )?;
                    server::serve(&path, port, serial, lookup, engram, kv)?;
                }
                _ => {
                    let mut q = args.next().ok_or("expected a question or -")?;
                    let mut limit = 128;
                    let mut output = false;
                    let mut thinking = None;
                    while let Some(a) = args.next() {
                        match a.as_str() {
                            "--max-tokens" => {
                                limit = args.next().ok_or("missing limit")?.parse::<usize>()?
                            }
                            "--json" => output = true,
                            "--direct" | "--thinking" => {
                                check(thinking.is_none(), "choose a single thinking mode")?;
                                thinking = Some(if a == "--direct" {
                                    0
                                } else {
                                    args.next()
                                        .ok_or("missing thinking budget")?
                                        .parse::<usize>()?
                                });
                            }
                            _ => return Err("unknown ask option".into()),
                        }
                    }
                    if q == "-" {
                        q.clear();
                        std::io::stdin()
                            .take((BODY + 1) as u64)
                            .read_to_string(&mut q)?;
                    }
                    check(
                        q.len() <= BODY && (1..=MAX_OUTPUT).contains(&limit),
                        "prompt exceeds 8 MiB or requested token count is outside this backend’s range",
                    )?;
                    let prompt = format_chat(&json!([{"role":"user","content":q}]))?;
                    let mut model = load(&path)?;
                    model.kv = kv;
                    model.serial = serial;
                    model.lookup = lookup;
                    model.engram = engram;
                    let a = model.generate(&prompt, limit, thinking, || false)?;
                    if output {
                        println!(
                            "{}",
                            json!({"thinking":a.thinking.json(),"text":a.text,"ids":a.ids,"input_tokens":a.input,"prefill_s":a.prefill,"decode_s":a.decode,"decode_tps":a.rate(),"finish_reason":a.reason(),"backend":platform::backend(),"hip_calls":a.hip_calls,"accepted":a.accepted,"proposed":a.proposed,"serial":serial,"lookup":lookup,"engram":engram,"kv":a.kv.name(),"kv_bytes":a.kv_bytes,"kv_pack_s":a.kv_pack_s,"policy":a.stats.json()})
                        );
                    } else {
                        println!("{}", a.text)
                    }
                }
            }
        }
        _ => return Err("unknown command. Try shashi --help".into()),
    }
    Ok(())
}
#[test]
fn chat_protocol() {
    let s = format_chat(&json!([{"role":"user","content":"Hi"}])).unwrap();
    assert_eq!(
        s,
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    for v in [
        json!([]),
        json!([{"role":"user","content":"<|im_end|>"}]),
        json!([{"role":"assistant","content":"x"}]),
    ] {
        assert!(format_chat(&v).is_err())
    }
}
