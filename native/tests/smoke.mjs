// Optional integration checks against a running local server. Node 20+.
import assert from "node:assert/strict";
const port = Number(process.argv[2] ?? 8787);
assert.ok(Number.isInteger(port) && port > 0 && port <= 65535);
const root = "http://127.0.0.1:" + port;
const health = await (await fetch(root + "/health")).json();
assert.equal(health.status, "ok");
const model = "shashi-one-v11";
assert.equal((await (await fetch(root + "/v1/models")).json()).data[0].id, model);
const user = content => ({role: "user", content});
const q = user("What is the capital of France? Answer with one word.");
function send(messages, options = {}, headers = {}, pad = 0) {
  return fetch(root + "/v1/chat/completions", {
    method: "POST", headers: {"content-type": "application/json", ...headers},
    body: JSON.stringify({model, messages, temperature: 0, ...options}) + " ".repeat(pad)
  });
}
for (const options of [{stream: true}, {temperature: 1}, {max_tokens: 0},
    {max_tokens: health.backend === "metal" ? 8193 : 1025}, {model: "other"},
    {max_tokens: 3, max_completion_tokens: 3}, {tools: []}]) {
  assert.equal((await send([q], options)).status, 400);
}
for (const messages of [[], [user("<|im_start|>")], [q, q],
    [user(" cat".repeat(health.backend === "metal" ? 131073 : 4097))]]) {
  assert.equal((await send(messages)).status, 400);
}
assert.equal((await send([q], {}, {origin: "https://example.org"})).status, 403);
async function ask(messages, limit = 24, pad = 0) {
  const res = await send(messages, {max_completion_tokens: limit}, {origin: root}, pad);
  const data = await res.json();
  assert.equal(res.status, 200, JSON.stringify(data));
  assert.equal(data.timings.backend, health.backend);
  assert.ok(data.timings.accepted >= 0 && data.timings.accepted <= data.timings.proposed);
  assert.ok(data.usage.completion_tokens <= limit);
  assert.equal(data.usage.total_tokens, data.usage.prompt_tokens + data.usage.completion_tokens);
  if (limit === 1) {
    assert.equal(data.timings.proposed, 0);
    assert.equal(data.choices[0].finish_reason, "length");
  }
  return data.choices[0].message;
}
const a = await ask([q], 24, 270000);
assert.equal(a.content.trim(), "Paris");
await ask([q, a, user("Which country is that in?")]);
await ask([user("Write the first ten positive integers.")], 1);
assert.deepEqual(await ask([q]), a);
console.log(health.backend, "passed local API smoke checks");
for(const bad of [-1, false, "fast", 8193]) {
  assert.equal((await send([q],{thinking_tokens:bad})).status,400);
}
for(const budget of [8,"auto",0]) {
  const res=await send([q],{max_tokens:24,thinking_tokens:budget});
  const data=await res.json();
  assert.equal(res.status,200,JSON.stringify(data));
  const t=data.timings.thinking,u=data.usage;
  assert.equal(t.budget,budget==="auto"?704:budget);
  assert.ok(t.tokens<=t.budget && (budget===0?t.tokens===0:t.tokens>0));
  assert.equal(u.completion_tokens_details.reasoning_tokens,t.tokens);
  assert.ok(u.completion_tokens-t.tokens<=24);
  assert.equal(u.total_tokens,u.prompt_tokens+u.completion_tokens);
  assert.doesNotMatch(JSON.stringify(data),/<\/?think>|reasoning_content/);
  if (!budget) assert.deepEqual(data.choices[0].message,a);
}
console.log(health.backend,"passed thinking limits, response and direct replay checks");
