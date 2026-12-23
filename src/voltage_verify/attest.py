# SPDX-License-Identifier: MIT
"""The part that runs inside the attested VM, as root.

It reads the manifest the verifier prepared, derives the two commitments, asks the Intel TDX
guest driver for a quote over ``commitment512`` (through the kernel's configfs TSM
interface), collects the GPU reports over ``commitment256`` (through the nv-attestation-sdk),
has NVIDIA's attestation service judge them, fetches the public collateral needed for offline
verification, and writes one bundle. It chooses nothing: every hash comes from the manifest.
"""

from __future__ import annotations

import errno
import http.client
import json
import os
import platform
import secrets
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jwt

from . import nvidia, pcs, tdx
from .bundle import Bundle
from .canonical import commitments
from .manifest import validate_manifest

TSM_REPORT_DIR = Path("/sys/kernel/config/tsm/report")
# NVIDIA's claims versions, in the order they are asked for, each with the address that serves it.
# 2.0 comes first: it is what the drivers in use today are attested with, and what every release of
# this tool reads. Drivers released with CUDA 13.5 and later (620.70.10 for one) write a report that
# NVIDIA only judges in 4.0; asked for less, the service answers NEWER_CLAIMS_NEEDED.
# https://docs.nvidia.com/attestation/specs/latest/opaque-data-format.html
NRAS_CLAIMS: tuple[tuple[str, str], ...] = (
    ("2.0", "https://nras.attestation.nvidia.com/v3/attest/gpu"),
    ("4.0", "https://nras.attestation.nvidia.com/v4/attest/gpu"),
)
NEWER_CLAIMS_NEEDED = 4024
NRAS_ATTEMPTS = 3
NRAS_OCSP_URL = "https://ocsp.ndis.nvidia.com/"
NRAS_RIM_URL = "https://rim.attestation.nvidia.com/v1/rim/"
NRAS_JWKS_URL = "https://nras.attestation.nvidia.com/.well-known/jwks.json"


class AttestError(RuntimeError):
    """Raised when evidence cannot be produced on this machine."""


def tsm_quote(report_data: bytes, attempts: int = 5) -> bytes:
    """Request a TDX quote through configfs TSM. Retries only on EINVAL (concurrent request)."""
    if len(report_data) != 64:
        raise AttestError("report_data must be exactly 64 bytes")
    if not TSM_REPORT_DIR.is_dir():
        raise AttestError(f"{TSM_REPORT_DIR} is missing: not a TDX guest, or configfs TSM not mounted (run as root)")
    for attempt in range(attempts):
        entry = TSM_REPORT_DIR / f"voltage-verify-{secrets.token_hex(4)}"
        try:
            entry.mkdir()
            (entry / "inblob").write_bytes(report_data)
            quote = (entry / "outblob").read_bytes()
            provider = (entry / "provider").read_text().strip() if (entry / "provider").exists() else ""
            if provider and provider != "tdx_guest":
                raise AttestError(f"TSM provider is {provider!r}, not tdx_guest")
            return quote
        except OSError as err:
            if err.errno != errno.EINVAL or attempt == attempts - 1:
                raise AttestError(f"TSM quote request failed: {err}") from err
            time.sleep(0.05 * (attempt + 1))
        finally:
            try:
                entry.rmdir()
            except OSError:
                pass
    raise AttestError("TSM quote request failed after retries")


def gpu_count() -> int:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        return int(pynvml.nvmlDeviceGetCount())
    except Exception:  # noqa: BLE001
        smi = shutil.which("nvidia-smi")
        if not smi:
            return 0
        out = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=30, check=False).stdout
        return sum(1 for line in out.splitlines() if line.startswith("GPU "))


def gpu_evidence(nonce_hex: str, mode: str) -> list[dict[str, Any]]:
    """The report and certificate chain of every GPU over our nonce, read by the nv-attestation-sdk."""
    try:
        from nv_attestation_sdk import attestation  # type: ignore
    except ImportError as err:
        raise AttestError("nv-attestation-sdk is not installed: pip install 'voltage-verify[attest]'") from err
    client = attestation.Attestation()
    client.set_name("voltage-verify")
    client.set_nonce(nonce_hex)
    client.add_verifier(
        attestation.Devices.GPU,
        attestation.Environment.REMOTE,
        NRAS_CLAIMS[0][1],
        "",
        ocsp_url=NRAS_OCSP_URL,
        rim_url=NRAS_RIM_URL,
    )
    if mode == "multi-gpu-ppcie":
        # On a multi-GPU node in NVIDIA Protected PCIe mode (Hopper HGX) the SDK refuses
        # "standalone" attestation; ppcie_mode=False means "not standalone" for this SDK version.
        options = {"ppcie_mode": False}
        try:
            evidence = client.get_evidence(options=options)
        except TypeError:
            evidence = client.get_evidence(options)
    else:
        # single-gpu and multi-gpu-nvle (NVLink encryption, Blackwell): each GPU is attested on
        # its own through the standalone path. NVLE is a link property, not something these
        # per-GPU tokens cover; verify.py states that outright (nvidia.scope).
        evidence = client.get_evidence()
    if not evidence:
        raise AttestError("the NVIDIA SDK returned no GPU evidence: is the GPU in confidential-computing mode and ready?")
    return list(evidence)


def _nras_post(url: str, body: bytes) -> bytes:
    """POST to NVIDIA's service, again on a dropped connection or a 5xx: the evidence stays valid."""
    headers = {"Content-Type": "application/json", "User-Agent": pcs.USER_AGENT}
    # The two settings the SDK reads from the environment for this same request.
    if os.environ.get("NVIDIA_ATTESTATION_SERVICE_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['NVIDIA_ATTESTATION_SERVICE_KEY']}"
    if os.environ.get("NV_ALLOW_HOLD_CERT") == "true":
        headers["X-NVIDIA-OCSP-ALLOW-CERT-HOLD"] = "true"
    problem = ""
    for attempt in range(NRAS_ATTEMPTS):
        if attempt:
            time.sleep(2 * attempt)
        try:
            request = urllib.request.Request(url, data=body, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as resp:  # noqa: S310
                return resp.read()
        except urllib.error.HTTPError as err:
            problem = f"HTTP {err.code}: {err.read(300).decode('utf-8', 'replace')}"
            if err.code < 500:
                break
        except (OSError, http.client.HTTPException) as err:
            problem = str(err) or type(err).__name__
    raise AttestError(f"NVIDIA's attestation service did not answer: {problem}")


def _nras_answer(raw: bytes) -> tuple[list[Any], bool, dict[str, dict[str, Any]]]:
    """NVIDIA's answer, its overall result and the claims of every GPU token, all still unverified."""
    try:
        answer = json.loads(raw)
        overall = nvidia.unverified_claims(answer[0][1])
        gpus = {name: nvidia.unverified_claims(token) for name, token in answer[1].items()}
        if not gpus:
            raise ValueError("no GPU token")
    except (ValueError, LookupError, TypeError, AttributeError) as err:
        raise AttestError(f"unexpected answer from NVIDIA's attestation service: {raw[:200]!r}") from err
    return answer, overall.get("x-nvidia-overall-att-result") is True, gpus


def _sdk_layout(answer: list[Any]) -> list[Any]:
    """The answer in the layout nv-attestation-sdk stores, which every reader of a bundle expects.

    The first element is an envelope the SDK signs with a public constant; so is this one. No
    check reads it: what counts are the tokens of ``answer``, signed by NVIDIA.
    """
    claims = {"iss": "voltage-verify", "iat": int(time.time()), "jti": secrets.token_hex(16)}
    envelope = jwt.encode(claims, "public constant: this envelope proves nothing", algorithm="HS256")
    return [["JWT", envelope], {"REMOTE_GPU_CLAIMS": answer}]


def nras_attest(nonce_hex: str, mode: str) -> Any:
    """Have NVIDIA's service judge the GPUs over our nonce. Returns the token array of the bundle.

    The GPUs are read once. The claims version is NVIDIA's to say: the first of ``NRAS_CLAIMS`` is
    asked for, and the next one only if NVIDIA answers that this evidence needs a newer version.
    """
    evidence = gpu_evidence(nonce_hex, mode)
    if len({item["arch"] for item in evidence}) != 1:
        raise AttestError(f"GPUs of different architectures: {sorted({str(item['arch']) for item in evidence})}")
    request = {
        "nonce": nonce_hex,
        "evidence_list": [{"evidence": item["evidence"], "certificate": item["certificate"]} for item in evidence],
        "arch": evidence[0]["arch"],
    }
    note = ""
    for version, url in NRAS_CLAIMS:
        body = json.dumps({**request, "claims_version": version}).encode()
        answer, accepted, gpus = _nras_answer(_nras_post(url, body))
        if accepted:
            print(f"NVIDIA accepted the GPU evidence (claims version {version}{note})")
            return _sdk_layout(answer)
        refusals = {name: nvidia.nras_refusal(claims) for name, claims in gpus.items()}
        if not any(refusal and refusal[0] == NEWER_CLAIMS_NEEDED for refusal in refusals.values()):
            reasons = "; ".join(f"{name}: {refusal[1]}" for name, refusal in refusals.items() if refusal)
            raise AttestError(f"NVIDIA refused the GPU evidence. {reasons or 'No reason given.'}")
        note = f": this driver's evidence needs more than {version}, code {NEWER_CLAIMS_NEEDED}"
    raise AttestError(
        f"NVIDIA asks for a claims version newer than {NRAS_CLAIMS[-1][0]}, the last one this release knows: "
        "upgrade voltage-verify"
    )


def fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": pcs.USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def environment_facts() -> dict[str, Any]:
    facts: dict[str, Any] = {"kernel": platform.release(), "python": platform.python_version()}
    smi = shutil.which("nvidia-smi")
    if smi:
        for key, args in (("gpus", ["-L"]), ("conf_compute", ["conf-compute", "-q"])):
            try:
                run = subprocess.run([smi, *args], capture_output=True, text=True, timeout=30, check=False)
                facts[key] = run.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                pass
    return facts


def run_attest(manifest_path: Path, out_path: Path, mode: str = "auto", with_collateral: bool = True) -> Bundle:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    com = commitments(manifest)

    quote_raw = tsm_quote(com.sha512)
    quote = tdx.parse_quote(quote_raw)
    if quote.report.report_data != com.sha512:
        raise AttestError("the TDX quote does not carry the requested report_data")

    if mode == "auto":
        mode = "multi-gpu-ppcie" if gpu_count() > 1 else "single-gpu"
    nras = nras_attest(com.sha256_hex, mode)

    # The NRAS JWKS is always embedded, even with --no-collateral: since 0.2.1 the verifier
    # takes NVIDIA signing keys from the bundle only, so a bundle without it cannot verify.
    jwks: dict[str, Any] | None = None
    try:
        jwks = fetch_json(NRAS_JWKS_URL)
    except Exception as err:  # noqa: BLE001
        print(f"warning: could not fetch NRAS JWKS, this bundle will NOT verify (keys come from the bundle): {err}")
    collateral: dict[str, Any] | None = None
    if with_collateral:
        try:
            pck = tdx.pck_info(quote.pck_leaf)
            collateral = {"intel": pcs.fetch_collateral(pck.fmspc, pcs.pck_ca_kind(quote)).to_json()}
        except Exception as err:  # noqa: BLE001
            print(f"warning: could not fetch Intel collateral for offline verification: {err}")

    bundle = Bundle(
        manifest=manifest,
        commitments={"sha256": com.sha256_hex, "sha512": com.sha512_hex},
        quote=quote.raw,
        report_data=com.sha512,
        nvidia_mode=mode,
        nras=nras,
        jwks=jwks,
        collateral=collateral,
        environment=environment_facts(),
        created_at=datetime.now(timezone.utc),
    )
    bundle.save(out_path)
    return bundle
