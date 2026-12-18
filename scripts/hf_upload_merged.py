#!/usr/bin/env python3
"""Upload a merged model dir to a public Hugging Face repo swcpeter/<name>.

Uses the custom.huggingface surrogate pattern (same as
~/workspace/proactivity/hf-upload-resume/hf_upload_lora.py): the registered
credential is attached as a surrogate by dynamic_credentials and swapped in
by Muse only on approved requests to registered hosts. No token ever appears
in this script, its arguments, or its output. Redirects are refused on
authenticated requests.

Flow:
  1. Collect files under --merged-dir (symlinks refused). --model-card /
     --license-file / --notice-file override README.md / LICENSE / NOTICE.
  2. Files >= --lfs-threshold-bytes go through Git LFS: streaming sha256,
     LFS batch API, then a streaming PUT via http.client with an explicit
     Content-Length (the multi-GB model.safetensors is never loaded into
     memory), then the LFS verify call when offered. Smaller files are
     inlined base64 in the commit.
  3. Abort if swcpeter/<repo-name> already exists with files (a lone
     auto-created .gitattributes does not count), so a rerun can never
     silently overwrite a published repo. If a previous attempt died before
     the commit, the repo is still empty and rerunning is safe: already
     uploaded LFS objects come back with no upload action.
  4. One NDJSON commit on main, then a post-commit check that the repo is
     public and its sibling list matches exactly what was committed
     (plus a possible auto-added .gitattributes).

--dry-run makes no network calls at all: it lists the plan (files, sizes,
sha256, LFS vs inline) and exits.

Usage:
    python3 hf_upload_merged.py --merged-dir merged/lora_p \
        --repo-name gemma4-e4b-phone-agent-merged-p \
        --model-card models/cards/merged_p.md \
        --license-file LICENSE --notice-file NOTICE --dry-run
"""

import argparse
import base64
import hashlib
import http.client
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HOSTS = ["huggingface.co", "cdn-lfs.huggingface.co",
         "cas-bridge.xethub.hf.co", "transfer.xethub.hf.co"]
OWNER = "swcpeter"
CHUNK = 8 * 1024 * 1024
REPO_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
SKIP_NAMES = {".DS_Store"}
SKIP_DIRS = {".git", "__pycache__"}


class UploadError(Exception):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused")


def req(url, method="GET", data=None, headers=None, auth=True, timeout=120):
    """Small request/response helper (never used for the LFS file body)."""
    r = urllib.request.Request(url, data=data, method=method)
    for k, v in (headers or {}).items():
        r.add_header(k, v)
    if auth:
        sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
        from dynamic_credentials import add_surrogate_to_request
        add_surrogate_to_request(r, "custom.huggingface", allowed_hosts=HOSTS)
    try:
        with urllib.request.build_opener(NoRedirect()).open(r, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_files(merged_dir: Path, overrides: dict) -> dict:
    """Return {repo_path: local_path}. overrides maps repo_path -> local_path
    for README.md/LICENSE/NOTICE and wins over files in the merged dir."""
    if not merged_dir.is_dir():
        raise UploadError(f"merged dir not found: {merged_dir}")
    for required in ("model.safetensors", "config.json"):
        if not (merged_dir / required).is_file():
            raise UploadError(f"{merged_dir} has no {required}; "
                              "is this a merged model dir?")
    if (merged_dir / "adapter_model.safetensors").exists():
        raise UploadError(f"{merged_dir} contains adapter_model.safetensors; "
                          "refusing to upload an adapter dir as a merged model")
    files = {}
    for p in sorted(merged_dir.rglob("*")):
        rel = p.relative_to(merged_dir)
        if any(part in SKIP_DIRS for part in rel.parts) or p.name in SKIP_NAMES:
            continue
        if p.is_symlink():
            raise UploadError(f"refusing to upload symlink: {p}")
        if p.is_file():
            files[rel.as_posix()] = p
    for repo_path, local in overrides.items():
        if local is None:
            continue
        if not local.is_file():
            raise UploadError(f"override file not found: {local}")
        files[repo_path] = local
    if "README.md" not in files:
        raise UploadError("no README.md in merged dir and no --model-card given; "
                          "refusing to publish a cardless public repo")
    if "LICENSE" not in files:
        print("warning: no LICENSE (merged dir or --license-file)", file=sys.stderr)
    if "NOTICE" not in files:
        print("warning: no NOTICE (merged dir or --notice-file)", file=sys.stderr)
    return files


def repo_existing_files(info: dict) -> list:
    """Sibling filenames that mean 'repo already has content'.

    HF auto-creates .gitattributes in a fresh repo; that alone is an empty
    repo a previous failed attempt may have left behind, not content.
    """
    siblings = [s.get("rfilename") for s in info.get("siblings", [])]
    return [s for s in siblings if s and s != ".gitattributes"]


def validate_lfs_href(href: str):
    parts = urllib.parse.urlsplit(href)
    host = parts.hostname or ""
    if parts.scheme != "https" or not (
            host == "huggingface.co" or host.endswith(".huggingface.co")
            or host.endswith(".hf.co")):
        raise UploadError(f"refusing LFS upload to unexpected URL host: {host!r}")
    return parts


def put_streaming(url: str, path: Path, size: int, headers: dict,
                  timeout: int = 600):
    """PUT a file body streamed from disk with explicit Content-Length.

    http.client does not follow redirects, and no auth header is added: the
    LFS batch API returns a pre-signed href. Returns (status, body[:500]).
    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https":
        conn = http.client.HTTPSConnection(parts.hostname, parts.port,
                                           timeout=timeout)
    elif parts.scheme == "http":
        conn = http.client.HTTPConnection(parts.hostname, parts.port,
                                          timeout=timeout)
    else:
        raise UploadError(f"unsupported LFS URL scheme: {parts.scheme!r}")
    target = parts.path + (("?" + parts.query) if parts.query else "")
    try:
        conn.putrequest("PUT", target, skip_accept_encoding=True)
        for k, v in headers.items():
            if k.lower() in ("content-length", "host"):
                continue  # we set Content-Length ourselves, exactly
            conn.putheader(k, v)
        conn.putheader("Content-Length", str(size))
        conn.endheaders()
        sent = 0
        with open(path, "rb") as f:
            while True:
                chunk = f.read(CHUNK)
                if not chunk:
                    break
                conn.send(chunk)
                sent += len(chunk)
        if sent != size:
            raise UploadError(f"{path}: sent {sent} bytes, expected {size} "
                              "(file changed during upload?)")
        resp = conn.getresponse()
        return resp.status, resp.read(500)
    finally:
        conn.close()


def upload(merged_dir: Path, repo_name: str, overrides: dict, *,
           lfs_threshold: int, summary: str, dry_run: bool):
    if not REPO_NAME_RE.match(repo_name):
        raise UploadError(f"invalid repo name {repo_name!r} "
                          "(bare name only, no owner/slash)")
    repo = f"{OWNER}/{repo_name}"
    files = collect_files(merged_dir, overrides)

    plan = []  # (repo_path, local_path, size, sha256, is_lfs)
    for repo_path in sorted(files):
        local = files[repo_path]
        size = local.stat().st_size
        plan.append((repo_path, local, size, sha256_file(local),
                     size >= lfs_threshold))
    print(f"repo: https://huggingface.co/{repo} (public)")
    for repo_path, local, size, oid, is_lfs in plan:
        print(f"  {'LFS   ' if is_lfs else 'inline'} {repo_path} "
              f"({size} bytes, sha256 {oid[:16]}...) <- {local}")
    if dry_run:
        print("dry-run: no network calls made")
        return

    st, body = req(f"https://huggingface.co/api/models/{repo}")
    print(repo, "pre-check", st)
    if st == 200:
        existing = repo_existing_files(json.loads(body))
        if existing:
            raise UploadError(f"{repo} already exists with files {existing}; "
                              "aborting to avoid overwrite")
        print(repo, "exists but empty; reusing")
    elif st != 404:
        raise UploadError(f"pre-check failed: HTTP {st} {body[:300]!r}")

    st, body = req("https://huggingface.co/api/repos/create", "POST",
                   json.dumps({"type": "model", "name": repo_name,
                               "private": False}).encode(),
                   {"Content-Type": "application/json"})
    print(repo, "create", st, body[:200])
    if st not in (200, 201, 409):
        raise UploadError(f"repo create failed: HTTP {st} {body[:300]!r}")

    lfs_plan = [p for p in plan if p[4]]
    if lfs_plan:
        st, body = req(
            f"https://huggingface.co/{repo}.git/info/lfs/objects/batch", "POST",
            json.dumps({"operation": "upload", "transfers": ["basic"],
                        "objects": [{"oid": oid, "size": size}
                                    for _, _, size, oid, _ in lfs_plan],
                        "hash_algo": "sha256"}).encode(),
            {"Accept": "application/vnd.git-lfs+json",
             "Content-Type": "application/vnd.git-lfs+json"})
        print(repo, "lfs batch", st, body[:500])
        if st != 200:
            raise UploadError(f"LFS batch failed: HTTP {st} {body[:300]!r}")
        objects = {o["oid"]: o for o in json.loads(body).get("objects", [])}
        for repo_path, local, size, oid, _ in lfs_plan:
            obj = objects.get(oid)
            if obj is None:
                raise UploadError(f"LFS batch response missing oid for {repo_path}")
            if obj.get("error"):
                raise UploadError(f"LFS batch error for {repo_path}: {obj['error']}")
            actions = obj.get("actions") or {}
            if "upload" not in actions:
                print(repo, repo_path, "LFS object already present")
                continue
            act = actions["upload"]
            validate_lfs_href(act["href"])
            print(repo, repo_path, f"streaming PUT {size} bytes...")
            st, body = put_streaming(act["href"], local, size,
                                     dict(act.get("header") or {}))
            print(repo, repo_path, "lfs upload PUT", st, body[:200])
            if st not in (200, 201):
                raise UploadError(f"LFS PUT failed for {repo_path}: "
                                  f"HTTP {st} {body[:300]!r}")
            if "verify" in actions:
                va = actions["verify"]
                validate_lfs_href(va["href"])
                st, body = req(va["href"], "POST",
                               json.dumps({"oid": oid, "size": size}).encode(),
                               {**(va.get("header") or {}),
                                "Accept": "application/vnd.git-lfs+json",
                                "Content-Type": "application/vnd.git-lfs+json"},
                               auth=False)
                print(repo, repo_path, "lfs verify", st, body[:200])
                if st not in (200, 201):
                    raise UploadError(f"LFS verify failed for {repo_path}: "
                                      f"HTTP {st} {body[:300]!r}")

    lines = [json.dumps({"key": "header", "value": {
        "summary": summary,
        "description": "Merged Gemma 4 E4B phone-agent model "
                       "(LoRA merged into base, bf16). See README.md."}})]
    for repo_path, local, size, oid, is_lfs in plan:
        if is_lfs:
            lines.append(json.dumps({"key": "lfsFile", "value": {
                "path": repo_path, "algo": "sha256", "oid": oid, "size": size}}))
        else:
            lines.append(json.dumps({"key": "file", "value": {
                "path": repo_path, "encoding": "base64",
                "content": base64.b64encode(local.read_bytes()).decode()}}))
    st, body = req(f"https://huggingface.co/api/models/{repo}/commit/main",
                   "POST", ("\n".join(lines) + "\n").encode(),
                   {"Content-Type": "application/x-ndjson"}, timeout=300)
    print(repo, "commit", st, body[:300])
    if st not in (200, 201):
        raise UploadError(f"commit failed: HTTP {st} {body[:300]!r} "
                          "(repo/LFS objects may exist; rerun is safe while "
                          "the repo has no committed files)")

    st, body = req(f"https://huggingface.co/api/models/{repo}")
    if st != 200:
        raise UploadError(f"post-commit check failed: HTTP {st} {body[:300]!r}")
    info = json.loads(body)
    siblings = {s.get("rfilename") for s in info.get("siblings", [])}
    expected = {repo_path for repo_path, *_ in plan}
    missing = expected - siblings
    extra = siblings - expected - {".gitattributes"}
    if info.get("private"):
        raise UploadError(f"{repo} is private after upload; expected public")
    if missing or extra:
        raise UploadError(f"post-commit sibling mismatch: missing={sorted(missing)} "
                          f"extra={sorted(extra)} siblings={sorted(siblings)}")
    print(repo, "verified public, siblings:", sorted(siblings))
    print(f"done: https://huggingface.co/{repo}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--merged-dir", required=True, type=Path)
    ap.add_argument("--repo-name", required=True,
                    help=f"bare repo name; uploaded as {OWNER}/<repo-name>, public")
    ap.add_argument("--model-card", type=Path, default=None,
                    help="markdown file uploaded as README.md")
    ap.add_argument("--license-file", type=Path, default=None,
                    help="file uploaded as LICENSE")
    ap.add_argument("--notice-file", type=Path, default=None,
                    help="file uploaded as NOTICE")
    ap.add_argument("--lfs-threshold-bytes", type=int, default=5 * 1024 * 1024,
                    help="files at least this large go through LFS "
                         "(default 5242880)")
    ap.add_argument("--summary", default="Upload merged Gemma 4 E4B phone-agent model",
                    help="commit summary")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the upload plan; make no network calls")
    args = ap.parse_args(argv)
    if args.lfs_threshold_bytes <= 0:
        ap.error("--lfs-threshold-bytes must be positive")
    overrides = {"README.md": args.model_card,
                 "LICENSE": args.license_file,
                 "NOTICE": args.notice_file}
    try:
        upload(args.merged_dir, args.repo_name, overrides,
               lfs_threshold=args.lfs_threshold_bytes,
               summary=args.summary, dry_run=args.dry_run)
    except UploadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
