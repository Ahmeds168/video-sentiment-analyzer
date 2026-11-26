"""Customer uploads ("intake").

Customers send files through the upload website (portal/), which streams them through the
spectra-view Worker into the private R2 bucket (cloudflare/src/intake.js). This module is
Spectra's side of it: create and revoke upload codes, list what arrived, download a file
for analysis, and delete it afterwards.

    intake/codes/{CODE}.json        upload code: client, limits, expiry, usage
    intake/submissions/{id}.json    a finished upload waiting in the inbox
    intake/files/{id}/{name}        the file itself
"""
from __future__ import annotations

import json
import re
import secrets
import time
from pathlib import Path

CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"     # no I, O, 0 or 1: easy to read out and type
CODE_RE = re.compile(r"SPC-[A-HJ-NP-Z2-9]{5}-[A-HJ-NP-Z2-9]{5}")
ID_RE = re.compile(r"[a-f0-9]{24}")
MAX_DAYS, MAX_FILES, MAX_MB = 90, 50, 4096


def new_code() -> str:
    body = "".join(secrets.choice(CODE_ALPHABET) for _ in range(10))
    return f"SPC-{body[:5]}-{body[5:]}"


class IntakeStore:
    def __init__(self, settings, shares):
        self.s = settings
        self.shares = shares                  # same R2 bucket and client as the share links

    def missing(self) -> list[str]:
        if self.shares._client is not None:   # a client was given directly (tests)
            return []
        need = {"VSA_R2_ACCOUNT_ID": self.s.r2_account_id, "VSA_R2_ACCESS_KEY_ID": self.s.r2_access_key_id,
                "VSA_R2_SECRET_ACCESS_KEY": self.s.r2_secret_access_key}
        return [k for k, v in need.items() if not v]

    @property
    def enabled(self) -> bool:
        return not self.missing()

    @property
    def client(self):
        return self.shares.client

    def link(self, code: str) -> str | None:
        return f"{self.s.portal_url}/?code={code}" if self.s.portal_url else None

    # ------------------------------------------------------------------ storage
    def _get(self, key: str) -> dict | None:
        try:
            return json.loads(self.client.get_object(Bucket=self.s.r2_bucket, Key=key)["Body"].read())
        except Exception as exc:
            if "NoSuchKey" in type(exc).__name__ or "NoSuchKey" in str(exc) or "404" in str(exc):
                return None
            raise

    def _put(self, key: str, value: dict):
        self.client.put_object(Bucket=self.s.r2_bucket, Key=key, Body=json.dumps(value).encode(),
                               ContentType="application/json")

    def _list(self, prefix: str) -> list[str]:
        keys, token = [], None
        while True:
            kw = {"Bucket": self.s.r2_bucket, "Prefix": prefix}
            if token:
                kw["ContinuationToken"] = token
            page = self.client.list_objects_v2(**kw)
            keys += [o["Key"] for o in page.get("Contents", [])]
            if not page.get("IsTruncated"):
                return keys
            token = page.get("NextContinuationToken")

    # -------------------------------------------------------------------- codes
    def create_code(self, client: str, days: float = 7, max_files: int = 5, max_mb: int = 2048) -> dict:
        client = " ".join((client or "").split())[:80]
        if not client:
            raise ValueError("Enter who the code is for")
        if not (0 < float(days) <= MAX_DAYS and 1 <= int(max_files) <= MAX_FILES and 1 <= int(max_mb) <= MAX_MB):
            raise ValueError(f"Limits: up to {MAX_DAYS} days, {MAX_FILES} files and {MAX_MB} MB per file")
        now = int(time.time())
        code = new_code()
        rec = {"code": code, "client": client, "created_at": now, "expires_at": now + int(float(days) * 86400),
               "max_files": int(max_files), "max_mb": int(max_mb), "used_files": 0, "used_bytes": 0, "revoked": False}
        self._put(f"intake/codes/{code}.json", rec)
        return self._code_public(rec)

    def list_codes(self) -> list[dict]:
        out = []
        for key in self._list("intake/codes/"):
            rec = self._get(key)
            if rec:
                out.append(self._code_public(rec))
        return sorted(out, key=lambda r: -r["created_at"])

    def revoke_code(self, code: str) -> bool:
        if not CODE_RE.fullmatch(code or ""):
            return False
        rec = self._get(f"intake/codes/{code}.json")
        if not rec:
            return False
        rec["revoked"] = True
        self._put(f"intake/codes/{code}.json", rec)
        return True

    def _code_public(self, rec: dict) -> dict:
        now = time.time()
        status = ("revoked" if rec.get("revoked") else "expired" if rec["expires_at"] <= now
                  else "used up" if rec.get("used_files", 0) >= rec["max_files"] else "active")
        return {**{k: rec.get(k) for k in ("code", "client", "created_at", "expires_at", "max_files", "max_mb",
                                          "used_files", "used_bytes")},
                "status": status, "link": self.link(rec["code"])}

    # -------------------------------------------------------------- submissions
    def list_submissions(self) -> list[dict]:
        out = []
        for key in self._list("intake/submissions/"):
            rec = self._get(key)
            if rec:
                out.append(self._sub_public(rec))
        return sorted(out, key=lambda r: -(r.get("uploaded_at") or 0))

    def get(self, sub_id: str) -> dict | None:
        if not ID_RE.fullmatch(sub_id or ""):
            return None
        return self._get(f"intake/submissions/{sub_id}.json")

    def download(self, sub_id: str, dest_dir: Path) -> Path:
        rec = self.get(sub_id)
        if not rec:
            raise FileNotFoundError("That upload no longer exists")
        dest = Path(dest_dir) / f"intake-{sub_id}{rec.get('ext', '')}"
        self.client.download_file(self.s.r2_bucket, rec["key"], str(dest))
        return dest

    def mark(self, sub_id: str, **fields) -> dict | None:
        rec = self.get(sub_id)
        if rec:
            rec.update(fields)
            self._put(f"intake/submissions/{sub_id}.json", rec)
        return rec

    def delete(self, sub_id: str) -> bool:
        rec = self.get(sub_id)
        if not rec:
            return False
        self.client.delete_objects(Bucket=self.s.r2_bucket, Delete={"Objects": [
            {"Key": rec["key"]}, {"Key": f"intake/submissions/{sub_id}.json"}]})
        return True

    @staticmethod
    def _sub_public(rec: dict) -> dict:
        return {k: rec.get(k) for k in ("id", "client", "code", "filename", "size", "mode", "language", "speakers", "genre",
                                        "notes", "contact", "uploaded_at", "status", "job_id")}
