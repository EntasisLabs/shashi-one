"""Build a portable Work preview without publishing a GitHub release.

Use a dedicated PRIVATE R2 bucket with public domains disabled. Configure
R2_ENDPOINT and R2_BUCKET as repository variables. Configure R2_ACCESS_KEY_ID
and R2_SECRET_ACCESS_KEY as bucket-scoped Actions secrets. Rerun the workflow
to renew an expired link. No executable from the ZIP runs in this workflow.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

REPO = "EntasisLabs/shashi-one"
TAG = "v0.1.0-work-vulkan.1"
RUNTIME = "shashi-work-windows-x64-vulkan-fast2.zip"
RUNTIME_SHA = "420a579f967dbb6d0a4ee0cd735d17b0014c0360dfb8c214745b922fc7f3118f"
MODEL = "shashi-one-v11.shashi"
MODEL_SHA = "603b1eadb0c33833812cf5b1871aa9fc7262ee544f268c9eacef313574813240"
PARTS = ("c57860dea5625f468ac175c866a7acbd82d5d7e8081c3c75c18acfaea1e07f04",
         "f9d3b6e4bdc829e3544ec21001c088d63fb717d6eb7f2626e3ec1eace050ad5f")
OUT = "Shashi-Work-Windows-x64-Vulkan-Fast2-Offline.zip"
ROOT = Path(os.getenv("RUNNER_TEMP", ".")) / "work-distribution"
LINK = "private-download-fast2.txt"


def run(args, **opts):
    return subprocess.run(args, check=True, **opts)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise SystemExit(f"SHA-256 mismatch for {path.name}")


def draft():
    data = json.loads(subprocess.check_output(
        ["gh", "release", "view", TAG, "--repo", REPO, "--json", "isDraft,tagName"]))
    if data != {"isDraft": True, "tagName": TAG}:
        raise SystemExit("Expected unpublished staging draft")


def package(folder):
    runtime = folder / RUNTIME
    verify(runtime, RUNTIME_SHA)
    with zipfile.ZipFile(runtime) as src:
        names = src.namelist()
        if (len(names) != len(set(n.lower() for n in names)) or
                not {"shashi-arc.exe", "shashi-gr.exe", "README.txt"} <= set(names) or
                any(not re.fullmatch(r"(?:tools/|examples/)?[a-zA-Z0-9_-]+[.](?:exe|txt|gr|json|md|ps1)", n)
                    for n in names) or sum(i.file_size for i in src.infolist()) > 250_000_000):
            raise SystemExit("Unexpected runtime layout")
        shutil.copyfile(runtime, folder / OUT)
    with zipfile.ZipFile(folder / OUT, "a", allowZip64=True) as dest:
        info = zipfile.ZipInfo(MODEL, (2026, 1, 1, 0, 0, 0))
        info.create_system = 3  # Pin creator metadata across Windows and Linux.
        info.external_attr = 0o100644 << 16
        h = hashlib.sha256()
        with dest.open(info, "w", force_zip64=True) as target:
            for i, expected in enumerate(PARTS, 1):
                part = folder / f"{MODEL}.part{i}"
                verify(part, expected)
                with part.open("rb") as inp:
                    while chunk := inp.read(4 << 20):
                        h.update(chunk)
                        target.write(chunk)
        if h.hexdigest() != MODEL_SHA:
            raise SystemExit("Invalid V11 digest")
    with zipfile.ZipFile(folder / OUT) as z:
        if z.testzip() is not None:
            raise SystemExit("ZIP verification failed")
    print("Verified portable archive", digest(folder / OUT), flush=True)


def assemble():
    draft()
    ROOT.mkdir(mode=0o700)
    for tag, asset in [(TAG, RUNTIME), ("v0.1.0-preview.1", MODEL + ".part?")]:
        run(["gh", "release", "download", tag, "--repo", REPO, "--dir", str(ROOT), "--pattern", asset])
    package(ROOT)


def publish():
    if not all(os.getenv(k) for k in ("R2_ENDPOINT", "R2_BUCKET", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")):
        raise SystemExit("Configure the two R2 variables and two R2 secrets, then rerun this workflow.")
    endpoint, bucket = os.environ["R2_ENDPOINT"].rstrip("/"), os.environ["R2_BUCKET"]
    if not re.fullmatch(r"https://[0-9a-f]{32}(?:[.](?:eu|fedramp))?[.]r2[.]cloudflarestorage[.]com", endpoint):
        raise SystemExit("Expected the Cloudflare S3 API endpoint")
    if not re.fullmatch("[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", bucket):
        raise SystemExit("Invalid bucket name")
    aws = ["aws", "--endpoint-url", endpoint]
    archive = ROOT / OUT
    sha = digest(archive)
    key = f"shashi/work/{TAG}/{sha}/{OUT}"
    def obj(op, *options):
        return subprocess.run([*aws, "s3api", op, "--bucket", bucket, "--key", key, *options],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    write = obj("put-object", "--if-none-match", "*", "--body", str(archive),
                "--content-type", "application/zip", "--cache-control", "private, no-store",
                "--content-disposition", f'attachment; filename="{OUT}"')
    if write.returncode and b"PreconditionFailed" not in write.stderr and b"412" not in write.stderr:
        raise SystemExit("Conditional R2 upload failed. Check endpoint, bucket and write permissions.")
    readback = ROOT / "readback.zip"
    if obj("get-object", str(readback)).returncode:
        raise SystemExit("Could not read back R2 object")
    verify(readback, sha)
    url = subprocess.check_output([*aws, "s3", "presign", f"s3://{bucket}/{key}", "--expires-in", "172800"],
                                  text=True).strip()
    if not url.startswith("https://") or "X-Amz-Signature=" not in url:
        raise SystemExit("Could not sign a private download")
    (ROOT / LINK).write_text(f"Private 48-hour link. Keep this draft unpublished.\n{url}\n\nSHA-256  {sha}\n")
    print("R2 readback verified. Link withheld from public logs.")


def deliver():
    draft()
    run(["gh", "release", "upload", TAG, "--repo", REPO, "--clobber", str(ROOT / LINK)])


if __name__ == "__main__":
    {"assemble": assemble, "publish": publish, "deliver": deliver}[sys.argv[1]]()
