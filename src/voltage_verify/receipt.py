# SPDX-License-Identifier: MIT
"""Verification receipts signed with ML-DSA-87 (FIPS 204), a signature a quantum computer cannot forge.

A receipt is what a verifier (voltagegpu.com, when it publishes a bundle) states about one bundle:
which file it checked, which manifest that file commits to, the result, check by check, and when.
Format ``voltage-verify-receipt/1``::

    {
      "payload": {
        "format": "voltage-verify-receipt/1",
        "proof_id": "<id of the published page, /verified/<id>>",
        "bundle_sha256": "<SHA-256 of the bundle file as published>",
        "manifest_sha256": "<SHA-256 of the canonical manifest: commitment256, the NVIDIA nonce>",
        "ok": true,
        "verdict": "VERIFIED",
        "checks": [{"id": "manifest.commitments", "result": "pass"}, ...],
        "verifier": {"id": "voltagegpu-verified/1", "build": "<commit>" | null},
        "verified_at": "2026-12-10T17:00:00Z",
        "key_id": "sha256:<SHA-256 of the signing key's SubjectPublicKeyInfo, DER>"
      },
      "signature": {"alg": "ML-DSA-87", "context": "voltage-verify-receipt/1", "value": "<base64>"}
    }

The signature is pure ML-DSA-87 with the context string above, over the canonical bytes of
``payload`` (canonical.canonical_bytes, the serialisation of the manifest).

What a valid receipt proves: the holder of the key signed this result for this bundle. It does
not make the ECDSA signatures inside the bundle (Intel P-256, NVIDIA P-384) quantum-resistant,
and ``verified_at`` is the signer's own clock: a date that does not depend on the signer needs
an external timestamp over the receipt (OpenTimestamps, not implemented here).

ML-DSA comes from ``cryptography`` 48 or later, imported only by this command: the ``pq`` extra
raises the floor of that dependency, the other commands do not need it.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .canonical import CanonicalError, canonical_bytes, commitments
from .verify import Report

FORMAT = "voltage-verify-receipt/1"
CONTEXT = FORMAT.encode("ascii")
ALG = "ML-DSA-87"
PUBLIC_KEY_BYTES = 2592
SIGNATURE_BYTES = 4627
MAX_RECEIPT_BYTES = 64 * 1024
MAX_KEY_BYTES = 16 * 1024
MAX_BUNDLE_BYTES = 32 * 1024 * 1024
PQ_INSTALL_HINT = 'ML-DSA-87 needs cryptography 48 or later, with ML-DSA: pip install "voltage-verify[pq]"'
RESULTS = ("pass", "fail", "warn")

_HEX64 = re.compile(r"[0-9a-f]{64}")
_PATTERNS: dict[str, re.Pattern[str]] = {
    "proof_id": re.compile(r"[A-Za-z0-9_-]{1,64}"),
    "bundle_sha256": _HEX64,
    "manifest_sha256": _HEX64,
    "verified_at": re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"),
    "key_id": re.compile(r"sha256:[0-9a-f]{64}"),
}
_CHECK_ID = re.compile(r"[a-z0-9_.-]{1,64}")
_VERIFIER_ID = re.compile(r"[A-Za-z0-9._/-]{1,64}")
_BUILD = re.compile(r"[0-9a-f]{7,40}")
_PAYLOAD_KEYS = {"format", "ok", "verdict", "checks", "verifier", *_PATTERNS}
MAX_CHECKS = 64
MAX_VERDICT = 2000


class ReceiptError(ValueError):
    """Raised when a receipt or a key is not usable."""


class PostQuantumUnavailableError(RuntimeError):
    """Raised when the installed ``cryptography`` cannot do ML-DSA-87."""


@dataclass(frozen=True)
class Receipt:
    payload: dict[str, Any]
    signature: bytes


def mldsa_module() -> Any:
    """The ML-DSA module of ``cryptography``, imported here only. Raises PostQuantumUnavailableError."""
    try:
        from cryptography.hazmat.backends.openssl.backend import backend
        from cryptography.hazmat.primitives.asymmetric import mldsa
    except ImportError as err:
        raise PostQuantumUnavailableError(PQ_INSTALL_HINT) from err
    if not backend.mldsa_supported():  # a cryptography built against an OpenSSL without ML-DSA
        raise PostQuantumUnavailableError(PQ_INSTALL_HINT)
    return mldsa


def key_id(public_key: Any) -> str:
    """``sha256:`` and the SHA-256 of the key's SubjectPublicKeyInfo in DER (`openssl pkey -pubin -outform DER`)."""
    from cryptography.hazmat.primitives import serialization

    der = public_key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return "sha256:" + hashlib.sha256(der).hexdigest()


def load_public_key(data: bytes) -> Any:
    """An ML-DSA-87 public key from a PEM or DER SubjectPublicKeyInfo. Raises ReceiptError for any other key."""
    mldsa = mldsa_module()
    from cryptography.hazmat.primitives import serialization

    try:
        if data.lstrip().startswith(b"-----BEGIN"):
            key = serialization.load_pem_public_key(data)
        else:
            key = serialization.load_der_public_key(data)
    except Exception as err:  # noqa: BLE001  ValueError, UnsupportedAlgorithm...: not a key this command reads
        raise ReceiptError(f"the key file is not an ML-DSA-87 public key ({type(err).__name__})") from err
    if not isinstance(key, mldsa.MLDSA87PublicKey):
        raise ReceiptError(f"the key file holds a {type(key).__name__}, not an ML-DSA-87 public key")
    return key


def _fail(field: str, why: str) -> ReceiptError:
    return ReceiptError(f"receipt payload field {field!r} {why}")


def _check_checks(value: Any) -> list[str]:
    if not isinstance(value, list) or len(value) > MAX_CHECKS:
        raise _fail("checks", f"must be a list of at most {MAX_CHECKS} entries")
    results = []
    for entry in value:
        if not isinstance(entry, dict) or set(entry) != {"id", "result"}:
            raise _fail("checks", 'entries must be {"id": ..., "result": ...}')
        if not isinstance(entry["id"], str) or not _CHECK_ID.fullmatch(entry["id"]):
            raise _fail("checks", "has an id that is not a check name")
        if entry["result"] not in RESULTS:
            raise _fail("checks", f"results must be one of {', '.join(RESULTS)}")
        results.append(entry["result"])
    return results


def _check_verifier(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != {"id", "build"}:
        raise _fail("verifier", 'must be {"id": ..., "build": ...}')
    if not isinstance(value["id"], str) or not _VERIFIER_ID.fullmatch(value["id"]):
        raise _fail("verifier", "has an id that is not a verifier name")
    build = value["build"]
    if build is not None and not (isinstance(build, str) and _BUILD.fullmatch(build)):
        raise _fail("verifier", "build must be null or a commit in lowercase hex")


def validate_payload(payload: Any) -> dict[str, Any]:
    """Check every field of a payload; return it unchanged. Raises ReceiptError."""
    if not isinstance(payload, dict) or set(payload) != _PAYLOAD_KEYS:
        raise ReceiptError(f"receipt payload must have exactly the fields {', '.join(sorted(_PAYLOAD_KEYS))}")
    if payload["format"] != FORMAT:
        raise _fail("format", f"is {str(payload['format'])[:40]!r}, this version reads {FORMAT}")
    for name, pattern in _PATTERNS.items():
        if not isinstance(payload[name], str) or not pattern.fullmatch(payload[name]):
            raise _fail(name, "is malformed")
    try:
        datetime.strptime(payload["verified_at"], "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as err:
        raise _fail("verified_at", "is not a date") from err
    if not isinstance(payload["ok"], bool):
        raise _fail("ok", "must be true or false")
    verdict = payload["verdict"]
    if not isinstance(verdict, str) or not 1 <= len(verdict) <= MAX_VERDICT or not verdict.isprintable():
        raise _fail("verdict", f"must be printable text of 1 to {MAX_VERDICT} characters")
    results = _check_checks(payload["checks"])
    _check_verifier(payload["verifier"])
    # A receipt says one thing: ok, a VERIFIED verdict and no failed check go together.
    if payload["ok"] != (verdict.startswith("VERIFIED") and "fail" not in results):
        raise _fail("verdict", "contradicts ok or the check results")
    return payload


def receipt_message(payload: dict[str, Any]) -> bytes:
    """The bytes that are signed: the canonical payload."""
    try:
        return canonical_bytes(payload)
    except (CanonicalError, UnicodeEncodeError) as err:
        raise ReceiptError(f"receipt payload cannot be canonicalised: {type(err).__name__}") from err


def parse_receipt(data: Any) -> Receipt:
    if not isinstance(data, dict) or set(data) != {"payload", "signature"}:
        raise ReceiptError('a receipt is {"payload": ..., "signature": ...} and nothing else')
    sig = data["signature"]
    if not isinstance(sig, dict) or set(sig) != {"alg", "context", "value"}:
        raise ReceiptError('receipt signature must be {"alg": ..., "context": ..., "value": ...}')
    if sig["alg"] != ALG:
        raise ReceiptError(f"receipt signature alg is {str(sig['alg'])[:20]!r}, this version reads {ALG}")
    if sig["context"] != FORMAT:
        raise ReceiptError(f"receipt signature context must be {FORMAT!r}")
    value = sig["value"]
    try:
        raw = base64.b64decode(value, validate=True) if isinstance(value, str) else b""
    except (binascii.Error, ValueError):
        raw = b""
    # One encoding per signature: the length of ML-DSA-87, and base64 as it encodes back.
    if len(raw) != SIGNATURE_BYTES or base64.b64encode(raw).decode("ascii") != value:
        raise ReceiptError(f"receipt signature value must be the base64 of {SIGNATURE_BYTES} bytes")
    payload = validate_payload(data["payload"])
    receipt_message(payload)
    return Receipt(payload, raw)


def load_receipt(path: Path) -> Receipt:
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_RECEIPT_BYTES + 1)
    except OSError as err:
        raise ReceiptError(f"cannot read {path}: {type(err).__name__}") from err
    if len(raw) > MAX_RECEIPT_BYTES:
        raise ReceiptError(f"{path} is larger than {MAX_RECEIPT_BYTES // 1024} KiB: not a receipt")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as err:
        raise ReceiptError(f"cannot read {path}: {type(err).__name__}") from err
    return parse_receipt(data)


def verify_mldsa87(public_key: Any, message: bytes, signature: bytes, context: bytes) -> bool:
    """Pure ML-DSA-87 verification (FIPS 204, Algorithm 3) with a context string."""
    from cryptography.exceptions import InvalidSignature

    try:
        public_key.verify(signature, message, context)
    except InvalidSignature:
        return False
    return True


def sign_receipt(payload: dict[str, Any], private_key: Any) -> dict[str, Any]:
    """Sign a payload with an ML-DSA-87 private key whose key id it names. Returns the receipt."""
    payload = validate_payload(payload)
    if payload["key_id"] != key_id(private_key.public_key()):
        raise ReceiptError("receipt payload key_id does not name the signing key")
    signature = private_key.sign(receipt_message(payload), CONTEXT)
    value = base64.b64encode(signature).decode("ascii")
    return {"payload": payload, "signature": {"alg": ALG, "context": FORMAT, "value": value}}


def _bundle_manifest_sha256(bundle: bytes) -> str | None:
    try:
        manifest = json.loads(bundle.decode("utf-8"))["manifest"]
        return commitments(manifest).sha256_hex if isinstance(manifest, dict) else None
    except (UnicodeDecodeError, ValueError, RecursionError, KeyError, TypeError):
        return None


def check_receipt(receipt: Receipt, public_key: Any, bundle: bytes | None = None, bundle_name: str = "the bundle") -> Report:
    """Key, signature, then (signed payload only) the link to a bundle file and the recorded verdict."""
    report = Report()
    p = receipt.payload
    given = key_id(public_key)
    if given != p["key_id"]:
        report.add("receipt.key", False, f"the receipt names key {p['key_id']}, the key given is {given}")
        return report
    report.add("receipt.key", True, f"signed with key {given}, the key given with --pubkey")
    if not verify_mldsa87(public_key, receipt_message(p), receipt.signature, CONTEXT):
        report.add("receipt.signature", False, "ML-DSA-87 signature does not match the payload: the receipt was altered")
        return report
    report.add("receipt.signature", True, f"ML-DSA-87 (FIPS 204) signature over the canonical payload, context {FORMAT}")
    if bundle is not None:
        digest = hashlib.sha256(bundle).hexdigest()
        report.add(
            "receipt.bundle",
            digest == p["bundle_sha256"],
            f"SHA-256 of {bundle_name} equals the receipt's bundle_sha256"
            if digest == p["bundle_sha256"]
            else f"SHA-256 of {bundle_name} is {digest[:16]}..., the receipt names {p['bundle_sha256'][:16]}... "
            "(download bundle.json from the proof's page: the published file is a sanitised copy of the upload)",
        )
        manifest = _bundle_manifest_sha256(bundle)
        report.add(
            "receipt.manifest",
            manifest == p["manifest_sha256"],
            "SHA-256 of the bundle's canonical manifest equals the receipt's manifest_sha256"
            if manifest == p["manifest_sha256"]
            else ("the bundle's manifest cannot be read" if manifest is None else "the bundle commits to another manifest"),
        )
    report.add("receipt.verdict", p["ok"], f"the receipt records {p['verdict']}")
    return report


def receipt_verdict(report: Report) -> str:
    return "RECEIPT VALID" if report.ok else f"RECEIPT NOT VALID ({', '.join(report.failed())})"
