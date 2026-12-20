// Metal integration probe. Only the optional test client needs Node.
import {spawnSync} from "node:child_process";
import assert from "node:assert/strict";

const [, , executable, size = "8193", kv = "geo4", mode] = process.argv;
const tokens = Number(size);
const fill = mode === "--fill";
assert.ok(executable && [8193, 32768, 131072].includes(tokens) &&
    (mode === undefined || fill) && process.argv.length <= 6,
  "Usage: node tests/retrieval.mjs PATH_TO_SHASHI [8193|32768|131072] [bf16|geo8|geo4] [--fill]");
assert.ok(["bf16", "geo8", "geo4"].includes(kv));

// These template costs include the user and assistant wrappers, counted by V11.
const budget = tokens - (fill ? 98 : 36);
const n = Math.floor(budget / 3);
const left = Math.floor(n / 2);
const task = fill
  ? "On the first line return just the access code from the log, including the hyphen. "
    + "On the next line output the integers 1 through 20000 in order, separated by commas. "
    + "Do not skip any integer. No explanation, no ellipses, no code. Start at 1 and continue until 20000."
  : "Return only the access code with its hyphen.";
const input = " sample log.".repeat(left) + "\nThe access code is BLUE-3951.\n"
  + " sample log.".repeat(n - left) + " cat".repeat(budget % 3) + "\n" + task;
const result = spawnSync(executable, [
  "--backend", "metal", "--kv", kv, "ask", "-", "--direct", "--max-tokens", "8192", "--json"
], {input, encoding: "utf8", stdio: ["pipe", "pipe", "inherit"]});
if (result.error) throw result.error;
assert.equal(result.status, 0, result.signal ?? "Generation failed");
const answer = JSON.parse(result.stdout);
console.log(JSON.stringify(answer));
assert.equal(answer.backend, "metal");
assert.equal(answer.input_tokens, tokens);
assert.equal(answer.kv, kv);
if (fill) {
  assert.equal(answer.ids.length, 8192, "early stop, reply capacity remains unproven");
  assert.equal(answer.finish_reason, "length");
  const [key, ...lines] = answer.text.trim().split(/\r?\n/);
  const parts = lines.join("\n").split(",").map(x => x.trim());
  const firstError = parts.findIndex((s, i) =>
    s !== String(i + 1) && !(i === parts.length - 1 && String(i + 1).startsWith(s)));
  console.error("Full reply generated. First counting error:", firstError < 0 ? "none" : firstError + 1);
  assert.equal(key.trim(), "BLUE-3951");
  assert.equal(parts[0], "1");
  assert.equal(firstError, -1, "capacity passed, number sequence diverged");
} else {
  assert.equal(answer.text.trim(), "BLUE-3951");
  assert.equal(answer.finish_reason, "stop");
}
