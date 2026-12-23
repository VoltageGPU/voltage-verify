# SPDX-License-Identifier: MIT
"""`attest` asks NVIDIA for the claims version the driver needs, without a number to pass.

The GPU reports are collected by NVIDIA's SDK (replaced here by a stand-in: no GPU in a test); the
request to NVIDIA's service is this tool's own. The answers are NVIDIA's, recorded on 23 December
2026 for an H100 with driver 620.70.10, or the ones kept in the older fixtures.
"""

from __future__ import annotations

import io
import json
import sys
import types
import urllib.error
from pathlib import Path

import pytest

from voltage_verify import attest, nvidia

RECORDED = json.loads(
    (Path(__file__).parent / "fixtures" / "nras_h100_driver620_2026-12-23.json").read_text(encoding="utf-8")
)
ANSWERS, NONCE = RECORDED["answers"], RECORDED["nonce"]
V3, V4 = (f"https://nras.attestation.nvidia.com/{v}/attest/gpu" for v in ("v3", "v4"))
EVIDENCE = [{"arch": "HOPPER", "certificate": "Q0VSVA==", "evidence": "UkVQT1JU", "nonce": NONCE}]


@pytest.fixture
def sdk(monkeypatch):
    """A stand-in for nv_attestation_sdk that hands over ``EVIDENCE`` and refuses to judge anything."""

    class Attestation:
        calls: list = []
        evidence: list = EVIDENCE

        def set_name(self, name): ...

        def set_nonce(self, nonce):
            self.calls.append(("nonce", nonce))

        def add_verifier(self, *args, **kwargs):
            self.calls.append(("verifier", args[0], args[1]))

        def get_evidence(self, options=None):
            self.calls.append(("evidence", options))
            return self.evidence

    module = types.ModuleType("nv_attestation_sdk.attestation")
    module.Attestation, Attestation.calls = Attestation, []
    module.Devices = types.SimpleNamespace(GPU="gpu")
    module.Environment = types.SimpleNamespace(REMOTE="remote")
    package = types.ModuleType("nv_attestation_sdk")
    package.attestation = module
    monkeypatch.setitem(sys.modules, "nv_attestation_sdk", package)
    monkeypatch.setitem(sys.modules, "nv_attestation_sdk.attestation", module)
    monkeypatch.delenv("NVIDIA_ATTESTATION_SERVICE_KEY", raising=False)
    monkeypatch.delenv("NV_ALLOW_HOLD_CERT", raising=False)
    return Attestation


@pytest.fixture
def nras(monkeypatch):
    """NVIDIA's service: answers in order, and keeps every request it received."""

    class Service:
        requests: list = []
        answers: list = []

        def __call__(self, request, timeout=None):
            self.requests.append(request)
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return io.BytesIO(answer if isinstance(answer, bytes) else json.dumps(answer).encode())

    service = Service()
    service.requests, service.answers = [], []
    monkeypatch.setattr(attest.urllib.request, "urlopen", service)
    monkeypatch.setattr(attest.time, "sleep", lambda seconds: None)
    return service


def _asked(service) -> list[tuple[str, str]]:
    return [(r.full_url, json.loads(r.data)["claims_version"]) for r in service.requests]


def _http(code: int, text: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(V3, code, "x", None, io.BytesIO(text.encode()))


def test_a_driver_that_works_in_2_0_gets_the_request_it_always_had(sdk, nras, nras_h200, capsys):
    nras.answers = [nras_h200[1]["REMOTE_GPU_CLAIMS"]]
    payload = attest.nras_attest(NONCE, "single-gpu")
    assert _asked(nras) == [(V3, "2.0")]
    # byte for byte what nv-attestation-sdk 2.7.3 sends (build_payload)
    assert nras.requests[0].data.decode() == json.dumps(
        {
            "nonce": NONCE,
            "evidence_list": [{"evidence": "UkVQT1JU", "certificate": "Q0VSVA=="}],
            "arch": "HOPPER",
            "claims_version": "2.0",
        }
    )
    assert payload[1] == nras_h200[1]
    assert capsys.readouterr().out.splitlines() == ["NVIDIA accepted the GPU evidence (claims version 2.0)"]


def test_code_4024_is_answered_with_version_4_0_on_v4(sdk, nras, capsys):
    nras.answers = [ANSWERS["v3 2.0"], ANSWERS["v4 4.0"]]
    payload = attest.nras_attest(NONCE, "single-gpu")
    assert _asked(nras) == [(V3, "2.0"), (V4, "4.0")]
    first, second = (json.loads(r.data) for r in nras.requests)
    assert {**first, "claims_version": "4.0"} == second, "same nonce, same evidence, another version"
    assert [c for c in sdk.calls if c[0] == "evidence"] == [("evidence", None)], "the GPU is read once"
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and "claims version 4.0" in out[0] and "code 4024" in out[0]
    assert nvidia.verify_nras(payload, RECORDED["jwks"], NONCE, require_devices=1).overall_ok


def test_the_payload_has_the_layout_every_reader_of_a_bundle_expects(sdk, nras):
    nras.answers = [ANSWERS["v3 2.0"], ANSWERS["v4 4.0"]]
    overall, verifier, devices = nvidia.split_tokens(attest.nras_attest(NONCE, "single-gpu"))
    assert verifier == ANSWERS["v4 4.0"][0][1] and devices == ANSWERS["v4 4.0"][1]
    assert nvidia.unverified_claims(overall)["iss"] == "voltage-verify"


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("v4 4.0, another nonce", "NONCE_NOT_MATCHING (code 4010)"),
        ("v4 4.0, one bit of the report changed", "INVALID_EVIDENCE_SIGNATURE (code 4013)"),
    ],
)
def test_any_other_refusal_stops_at_once_with_nvidia_s_reason(sdk, nras, answer, reason):
    nras.answers = [ANSWERS[answer]]
    with pytest.raises(attest.AttestError) as err:
        attest.nras_attest(NONCE, "single-gpu")
    assert reason in str(err.value) and "GPU-0" in str(err.value)
    assert len(nras.requests) == 1


def test_a_version_newer_than_4_0_says_to_upgrade_the_tool(sdk, nras):
    nras.answers = [ANSWERS["v3 2.0"], ANSWERS["v4 3.0"]]
    with pytest.raises(attest.AttestError, match="upgrade voltage-verify"):
        attest.nras_attest(NONCE, "single-gpu")
    assert len(nras.requests) == 2


def test_a_dropped_connection_or_a_server_error_is_tried_again(sdk, nras, nras_h200):
    nras.answers = [ConnectionResetError("reset"), _http(503, "busy"), nras_h200[1]["REMOTE_GPU_CLAIMS"]]
    attest.nras_attest(NONCE, "single-gpu")
    assert _asked(nras) == [(V3, "2.0")] * 3


@pytest.mark.parametrize(
    ("answers", "message", "requests"),
    [
        ([TimeoutError("timed out")] * 3, "timed out", 3),
        ([lambda: _http(500, "down")] * 3, "HTTP 500", 3),
        ([lambda: _http(400, '{"message": "bad nonce"}')], "HTTP 400.*bad nonce", 1),
        ([b"<html>"], "unexpected answer", 1),
        ([{"errorCode": 1}], "unexpected answer", 1),
        ([[["JWT", "a.b"], {}]], "unexpected answer", 1),
        ([[ANSWERS["v4 4.0"][0], {}]], "unexpected answer", 1),
        ([[["JWT", None], {"GPU-0": 3}]], "unexpected answer", 1),
    ],
)
def test_an_unusable_answer_is_an_attest_error_not_a_traceback(sdk, nras, answers, message, requests):
    nras.answers = [a() if callable(a) else a for a in answers]
    with pytest.raises(attest.AttestError, match=message):
        attest.nras_attest(NONCE, "single-gpu")
    assert len(nras.requests) == requests


def test_no_evidence_is_said_plainly_and_nothing_is_sent(sdk, nras):
    sdk.evidence = []
    with pytest.raises(attest.AttestError, match="no GPU evidence"):
        attest.nras_attest(NONCE, "single-gpu")
    assert nras.requests == []


def test_the_multi_gpu_mode_still_asks_the_sdk_for_a_non_standalone_collection(sdk, nras, nras_ppcie):
    sdk.evidence = [{**EVIDENCE[0], "evidence": f"R1BV{i}"} for i in range(8)]
    nras.answers = [nras_ppcie[1]["REMOTE_GPU_CLAIMS"]]
    attest.nras_attest(NONCE, "multi-gpu-ppcie")
    assert ("evidence", {"ppcie_mode": False}) in sdk.calls
    assert [e["evidence"] for e in json.loads(nras.requests[0].data)["evidence_list"]] == [f"R1BV{i}" for i in range(8)]


def test_the_environment_variables_of_the_sdk_keep_their_effect(sdk, nras, nras_h200, monkeypatch):
    monkeypatch.setenv("NVIDIA_ATTESTATION_SERVICE_KEY", "example-key")
    monkeypatch.setenv("NV_ALLOW_HOLD_CERT", "true")
    nras.answers = [nras_h200[1]["REMOTE_GPU_CLAIMS"]]
    attest.nras_attest(NONCE, "single-gpu")
    headers = {k.lower(): v for k, v in nras.requests[0].header_items()}
    assert headers["authorization"] == "Bearer example-key"
    assert headers["x-nvidia-ocsp-allow-cert-hold"] == "true"
    assert headers["content-type"] == "application/json"
