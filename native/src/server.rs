use super::{
    check,
    context::{Mode, BODY, MAX_OUTPUT},
    engine::Answer,
    format_chat, load, Result, MODEL,
};
use axum::{
    extract::{DefaultBodyLimit, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use std::{
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::{mpsc, oneshot};

struct Job {
    prompt: String,
    limit: usize,
    thinking: Option<usize>,
    tx: oneshot::Sender<Result<Answer>>,
}
type Queue = mpsc::Sender<Job>;
fn fail(code: StatusCode, msg: &str) -> Response {
    (
        code,
        Json(json!({"error":{"message":msg,"type":"shashi_error"}})),
    )
        .into_response()
}
fn parse(v: &Value) -> Result<(String, usize, Option<usize>)> {
    let map = v.as_object().ok_or("expected JSON object")?;
    check(v["model"] == MODEL, "use model shashi-one-v11")?;
    check(
        map.keys().all(|s| {
            matches!(
                s.as_str(),
                "model"
                    | "messages"
                    | "max_tokens"
                    | "max_completion_tokens"
                    | "temperature"
                    | "thinking_tokens"
                    | "stream"
            )
        }),
        "unsupported request option",
    )?;
    check(
        map.get("stream").is_none_or(|v| v == false)
            && map
                .get("temperature")
                .is_none_or(|v| v.as_f64() == Some(0.)),
        "only non-streaming greedy text is supported",
    )?;
    check(
        !map.contains_key("max_tokens") || !map.contains_key("max_completion_tokens"),
        "specify one limit",
    )?;
    let limit = match map
        .get("max_tokens")
        .or_else(|| map.get("max_completion_tokens"))
    {
        None => 128,
        Some(n) => n.as_u64().ok_or("invalid token limit")? as usize,
    };
    check((1..=MAX_OUTPUT).contains(&limit), "invalid token limit")?;
    let thinking = match map.get("thinking_tokens") {
        None => Some(0),
        Some(Value::String(s)) if s == "auto" => None,
        Some(n) => Some(n.as_u64().filter(|v| *v <= MAX_OUTPUT as u64).ok_or(
            "thinking_tokens must be auto or a nonnegative integer within the backend limit",
        )? as usize),
    };
    Ok((format_chat(&v["messages"])?, limit, thinking))
}
async fn complete(State(queue): State<Queue>, Json(v): Json<Value>) -> Response {
    let (prompt, limit, thinking) = match parse(&v) {
        Ok(p) => p,
        Err(e) => return fail(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let (tx, rx) = oneshot::channel();
    if queue
        .try_send(Job {
            prompt,
            limit,
            thinking,
            tx,
        })
        .is_err()
    {
        return fail(StatusCode::SERVICE_UNAVAILABLE, "Shashi is busy");
    }
    let a = match rx.await {
        Ok(Ok(a)) => a,
        Ok(Err(e)) => return fail(StatusCode::BAD_REQUEST, &e.to_string()),
        Err(_) => return fail(StatusCode::INTERNAL_SERVER_ERROR, "worker unavailable"),
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    Json(json!({
  "id":format!("chatcmpl-{}",now.as_nanos()),"object":"chat.completion","created":now.as_secs(),"model":MODEL,
  "choices":[{"index":0,"message":{"role":"assistant","content":a.text},"finish_reason":a.reason()}],
  "usage":{"prompt_tokens":a.input,"completion_tokens":a.ids.len()+a.thinking.tokens,"total_tokens":a.input+a.ids.len()+a.thinking.tokens,
      "completion_tokens_details":{"reasoning_tokens":a.thinking.tokens}},
  "timings":{"thinking":a.thinking.json(),"hip_calls":a.hip_calls,"backend":crate::platform::backend(),"prefill_s":a.prefill,"decode_s":a.decode,"decode_tps":a.rate(),"accepted":a.accepted,"proposed":a.proposed,"kv":a.kv.name(),"kv_bytes":a.kv_bytes,"kv_pack_s":a.kv_pack_s,"policy":a.stats.json()}
 })).into_response()
}
async fn local(State(port): State<u16>, request: Request, next: Next) -> Response {
    let h = request.headers();
    let host = h.get("host").and_then(|v| v.to_str().ok()).unwrap_or("");
    if !(host == format!("127.0.0.1:{port}") || host == format!("localhost:{port}"))
        || h.get("origin")
            .is_some_and(|v| v.as_bytes() != format!("http://{host}").as_bytes())
        || h.get("sec-fetch-site")
            .is_some_and(|v| v != "same-origin" && v != "none")
    {
        return fail(StatusCode::FORBIDDEN, "Local requests only");
    }
    let mut res = next.run(request).await;
    let h = res.headers_mut();
    h.insert("cache-control", "no-store".parse().unwrap());
    h.insert("content-security-policy","default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'".parse().unwrap());
    res
}
pub fn serve(
    path: &Path,
    port: u16,
    serial: bool,
    lookup: bool,
    engram: bool,
    kv: Mode,
) -> Result<()> {
    let bind = std::net::TcpListener::bind(("127.0.0.1", port))?;
    bind.set_nonblocking(true)?;
    let mut engine = load(path)?;
    engine.kv = kv;
    engine.serial = serial;
    engine.lookup = lookup;
    engine.engram = engram;
    let (tx, mut rx) = mpsc::channel::<Job>(1);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    std::thread::spawn(move || {
        runtime.block_on(async move{
    let listener=tokio::net::TcpListener::from_std(bind).unwrap();
    let app=Router::new()
      .route("/",get(||async{Html(include_str!("chat.html").replace("__BACKEND__",crate::platform::backend()).replace("__LIMITS__",crate::platform::LIMITS))}))
      .route("/health",get(||async{Json(json!({"status":"ok","model":MODEL,"backend":crate::platform::backend(),"limits":crate::platform::LIMITS}))}))
      .route("/v1/models",get(||async{Json(json!({"object":"list","data":[{"object":"model","id":MODEL,"owned_by":"local","created":0}]}))}))
      .route("/v1/chat/completions",post(complete))
      .layer(DefaultBodyLimit::max(BODY))
      .layer(middleware::from_fn_with_state(port,local))
      .with_state(tx);
    eprintln!("Chat   http://127.0.0.1:{port}\nAPI    http://127.0.0.1:{port}/v1\nPress Ctrl-C to stop.");
    if let Err(e)=axum::serve(listener,app).await{eprintln!("{e}")}
 })
    });
    while let Some(job) = rx.blocking_recv() {
        if !job.tx.is_closed() {
            let result =
                engine.generate(&job.prompt, job.limit, job.thinking, || job.tx.is_closed());
            let _ = job.tx.send(result);
        }
    }
    Err("server stopped".into())
}
#[test]
fn request_rules() {
    let mut v =
        json!({"model":MODEL,"messages":[{"role":"user","content":"answer"}],"temperature":0});
    assert_eq!(parse(&v).unwrap().1, 128);
    assert_eq!(parse(&v).unwrap().2, Some(0));
    v["thinking_tokens"] = json!("auto");
    assert_eq!(parse(&v).unwrap().2, None);
    for bad in [
        json!(true),
        json!(-1),
        json!(0.5),
        json!(null),
        json!(MAX_OUTPUT + 1),
    ] {
        v["thinking_tokens"] = bad;
        assert!(parse(&v).is_err());
    }
    v["thinking_tokens"] = json!(704);
    assert_eq!(parse(&v).unwrap().2, Some(704));
    v["stream"] = json!(true);
    assert!(parse(&v).is_err());
    v["stream"] = json!(false);
    v["max_tokens"] = json!(0);
    assert!(parse(&v).is_err());
}
