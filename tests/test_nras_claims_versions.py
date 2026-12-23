# SPDX-License-Identifier: MIT
"""NVIDIA's claims version 4.0, next to 2.0.

Drivers released with CUDA 13.5 and later write a GPU report that NVIDIA's service only judges in
claims version 4.0 (on /v4/attest/gpu); asked for 2.0 or 3.0 it answers with code 4024. Version 4.0
has no ``...-report-cert-chain-validated`` claim: the certificate chains are described in objects.
Up to 0.5.0 a valid 4.0 answer was therefore refused.

The answers in the fixture are NVIDIA's own, for one H100 with driver 620.70.10. Claims that NVIDIA
never signed together (a revoked chain next to a good verdict) only exist under a key made here.
"""

from __future__ import annotations

import base64
import copy
import dataclasses
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from test_nras_binding import EXAMPLE, pinned  # noqa: F401  (a fixture)

from voltage_verify import nvidia
from voltage_verify.bundle import Bundle
from voltage_verify.selftest import MUTATIONS
from voltage_verify.verify import verify_bundle

RECORDED = json.loads(
    (Path(__file__).parent / "fixtures" / "nras_h100_driver620_2026-12-23.json").read_text(encoding="utf-8")
)
NONCE, JWKS = RECORDED["nonce"], RECORDED["jwks"]
ACCEPTED = "v4 4.0"
REFUSED = sorted(set(RECORDED["answers"]) - {ACCEPTED})


def _payload(name: str) -> list:
    """An NRAS answer in the layout a bundle stores."""
    return [["JWT", RECORDED["answers"][name][0][1]], {"REMOTE_GPU_CLAIMS": copy.deepcopy(RECORDED["answers"][name])}]


def _real_claims() -> dict:
    claims = nvidia.unverified_claims(RECORDED["answers"][ACCEPTED][1]["GPU-0"])
    return {k: v for k, v in claims.items() if k not in {"iss", "iat", "nbf", "exp", "jti", "eat_nonce"}}


# --- NVIDIA's own answers -------------------------------------------------------------------


def test_a_real_4_0_answer_verifies():
    res = nvidia.verify_nras(_payload(ACCEPTED), JWKS, NONCE, require_devices=1, allowed_hwmodels={"GH100"})
    assert res.overall_ok, res.policy_failures
    assert res.claims_version == "4.0"
    assert res.devices[0].claims["x-nvidia-gpu-driver-version"] == "620.70.10"


def test_a_real_2_0_answer_still_verifies_and_says_so(nras_ppcie, jwks):
    nonce = nvidia.unverified_claims(nvidia.split_tokens(nras_ppcie)[1])["eat_nonce"]
    res = nvidia.verify_nras(nras_ppcie, jwks, nonce, require_devices=8)
    assert res.overall_ok, res.policy_failures
    assert res.claims_version == "2.0"


@pytest.mark.parametrize("name", REFUSED)
def test_every_answer_nvidia_refused_is_refused(name):
    res = nvidia.verify_nras(_payload(name), JWKS, NONCE)
    assert not res.overall_ok
    assert "x-nvidia-overall-att-result is not true" in res.policy_failures


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("v3 2.0", "EVIDENCE_REQUIRES_NEWER_CLAIMS_VERSION (code 4024)"),
        ("v4 4.0, another nonce", "NONCE_NOT_MATCHING (code 4010)"),
        ("v4 4.0, one bit of the report changed", "INVALID_EVIDENCE_SIGNATURE (code 4013)"),
    ],
)
def test_nvidia_s_own_reason_is_shown(name, reason):
    failures = nvidia.verify_nras(_payload(name), JWKS, NONCE).policy_failures
    assert any(f.startswith("GPU-0: refused by NVIDIA") and reason in f for f in failures), failures


def test_a_real_4_0_answer_for_another_nonce_is_refused():
    res = nvidia.verify_nras(_payload(ACCEPTED), JWKS, "00" * 32)
    assert not res.overall_ok and res.nonce_mismatch == ["verifier", "GPU-0"]


@pytest.mark.parametrize("which", ["verifier", "GPU-0"])
def test_one_changed_character_in_a_4_0_token_is_refused(which):
    payload = _payload(ACCEPTED)
    claims = payload[1]["REMOTE_GPU_CLAIMS"]
    token = claims[0][1] if which == "verifier" else claims[1]["GPU-0"]
    head, body, signature = token.split(".")
    data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    data["iat"] += 1
    forged = base64.urlsafe_b64encode(json.dumps(data, separators=(",", ":")).encode()).decode().rstrip("=")
    if which == "verifier":
        claims[0][1] = ".".join([head, forged, signature])
    else:
        claims[1]["GPU-0"] = ".".join([head, forged, signature])
    with pytest.raises(nvidia.NrasError, match="signature does not verify"):
        nvidia.verify_nras(payload, JWKS, NONCE)


def test_a_4_0_gpu_token_cannot_replace_the_one_of_another_answer():
    payload = _payload(ACCEPTED)
    payload[1]["REMOTE_GPU_CLAIMS"][1]["GPU-0"] = RECORDED["answers"]["v4 3.0"][1]["GPU-0"]
    with pytest.raises(nvidia.NrasError, match="not the one the verifier token lists"):
        nvidia.verify_nras(payload, JWKS, NONCE)


# --- what NVIDIA never signed: each claim of the 4.0 policy, broken alone --------------------


def _signed(pinned, device: dict, version: object = "4.0") -> list:  # noqa: F811
    """One GPU, a good overall result, exactly these device claims, signed with the test key."""
    token = pinned.token(device)
    submods = {"GPU-0": ["DIGEST", ["SHA-256", hashlib.sha256(token.encode()).hexdigest()]]}
    verifier = pinned.token({"x-nvidia-overall-att-result": True, "submods": submods, "x-nvidia-ver": version})
    return [["JWT", verifier], {"REMOTE_GPU_CLAIMS": [["JWT", verifier], {"GPU-0": token}]}]


def _judge(pinned, device: dict, version: object = "4.0"):  # noqa: F811
    return nvidia.verify_nras(_signed(pinned, device, version), {"keys": [pinned.jwk]}, pinned.nonce)


def test_the_real_claims_pass_under_the_test_key(pinned):  # noqa: F811
    assert _judge(pinned, _real_claims()).overall_ok


CHAINS = [
    "x-nvidia-gpu-attestation-report-cert-chain",
    "x-nvidia-gpu-driver-rim-cert-chain",
    "x-nvidia-gpu-vbios-rim-cert-chain",
]
BAD_LINKS = [
    ("x-nvidia-cert-status", "expired"),
    ("x-nvidia-cert-ocsp-status", "revoked"),
    ("x-nvidia-cert-ocsp-status", "unknown"),
    ("x-nvidia-cert-ocsp-nonce-matches", False),
    ("x-nvidia-cert-ocsp-response-valid", False),
]


@pytest.mark.parametrize("chain", CHAINS)
@pytest.mark.parametrize(("claim", "value"), BAD_LINKS)
def test_a_certificate_chain_that_is_not_fully_good_is_refused(pinned, chain, claim, value):  # noqa: F811
    device = _real_claims()
    device[chain] = {**device[chain], claim: value}
    res = _judge(pinned, device)
    assert not res.overall_ok
    assert any(chain in f and claim in f for f in res.policy_failures), res.policy_failures


@pytest.mark.parametrize("chain", CHAINS)
@pytest.mark.parametrize("value", [None, True, "valid", [], {}])
def test_a_certificate_chain_that_is_missing_or_not_an_object_is_refused(pinned, chain, value):  # noqa: F811
    assert not _judge(pinned, {**_real_claims(), chain: value}).overall_ok


@pytest.mark.parametrize(
    ("claim", "value"),
    [
        ("measres", "fail"),
        ("measres", None),
        ("secboot", False),
        ("dbgstat", "enabled"),
        ("x-nvidia-gpu-attestation-report-nonce-match", False),
        ("x-nvidia-gpu-attestation-report-signature-verified", False),
        ("x-nvidia-gpu-attestation-report-cert-chain-fwid-match", False),
        ("x-nvidia-gpu-claims-version", "2.0"),
        ("x-nvidia-gpu-claims-version", None),
        ("x-nvidia-mismatch-opaque-data-records", [{"id": 37, "name": "FSP_UCODE_MIN_SVN"}]),
    ],
)
def test_every_other_claim_of_the_4_0_policy_is_required(pinned, claim, value):  # noqa: F811
    res = _judge(pinned, {**_real_claims(), claim: value})
    assert not res.overall_ok
    assert any(claim in f for f in res.policy_failures), res.policy_failures


def test_the_old_boolean_does_not_stand_in_for_the_4_0_chain(pinned):  # noqa: F811
    device = {**_real_claims(), "x-nvidia-gpu-attestation-report-cert-chain-validated": True}
    del device["x-nvidia-gpu-attestation-report-cert-chain"]
    assert not _judge(pinned, device).overall_ok


def test_4_0_claims_do_not_pass_as_2_0(pinned):  # noqa: F811
    res = _judge(pinned, _real_claims(), version="2.0")
    assert any("cert-chain-validated" in f for f in res.policy_failures)


@pytest.mark.parametrize("version", ["3.0", "5.0", "4", "", 4.0, ["4.0"], {"v": "4.0"}, True, None])
def test_an_unknown_claims_version_is_refused_by_name(pinned, version):  # noqa: F811
    res = _judge(pinned, _real_claims(), version=version)
    assert not res.overall_ok
    assert any("claims version" in f and "2.0, 4.0" in f for f in res.policy_failures), res.policy_failures


# --- a whole bundle -------------------------------------------------------------------------


@pytest.fixture
def bundle_4_0(pinned) -> Bundle:  # noqa: F811
    """The reference bundle (real manifest, real TDX quote) with a 4.0 GPU answer over its commitment."""
    example = Bundle.load(EXAMPLE)
    pinned.nonce = example.commitments["sha256"]
    return dataclasses.replace(
        example,
        nras=_signed(pinned, _real_claims()),
        jwks={"keys": [pinned.jwk]},
        nvidia_mode="single-gpu",
        created_at=datetime.now(timezone.utc),
    )


AT = datetime(2026, 9, 12, tzinfo=timezone.utc)


def test_a_4_0_bundle_verifies_and_names_the_claims_version(bundle_4_0):
    report = verify_bundle(bundle_4_0, online=False, at=AT)
    lines = {c.name: c for c in report.checks}
    assert report.ok, report.failed()
    assert "claims version 4.0" in lines["nvidia.policy"].detail
    assert report.facts["nvidia"]["claims_version"] == "4.0"


def test_a_2_0_bundle_prints_the_same_policy_line_as_before():
    report = verify_bundle(Bundle.load(EXAMPLE), online=False, at=AT)
    line = next(c.detail for c in report.checks if c.name == "nvidia.policy")
    assert line == (
        "overall result true, every GPU: measurements ok, secure boot on, debug off, "
        "nonce matched, report signature and chain validated"
    )
    assert report.facts["nvidia"]["claims_version"] == "2.0"


@pytest.mark.parametrize("mutation", MUTATIONS, ids=lambda m: m.name)
def test_the_selftest_mutations_are_all_refused_on_a_4_0_bundle(bundle_4_0, mutation):
    report = verify_bundle(mutation.apply(bundle_4_0), online=False, at=AT)
    assert not report.ok and set(report.failed()) & set(mutation.must_fail), report.failed()
