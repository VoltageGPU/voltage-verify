# SPDX-License-Identifier: MIT
"""What a VERIFIED does not cover is said next to it: fields nobody signed, a challenge that was
not given, an empty one. The RESULT line and the exit codes stay the ones of 0.6.0."""

import base64
import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from voltage_verify import tdx, verify
from voltage_verify.bundle import Bundle
from voltage_verify.cli import build_parser, main
from voltage_verify.selftest import MUTATIONS
from voltage_verify.verify import verify_bundle

EXAMPLE = Path(__file__).parent.parent / "examples" / "hello-workload" / "bundle-8xh100-2026-09-12.json"
CHALLENGE = "ef7f54c160627ee536a02b5e73896ac4b1ac2cdefdb7cfaaf2366a7d33cc8731"
AT = datetime(2026, 9, 12, tzinfo=timezone.utc)
OFFLINE = ["--offline", "--accept-offline-tcb", "--max-collateral-age", "36500"]
ALTERED = "bundle.unsigned"


@pytest.fixture
def raw() -> dict:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def _report(data: dict):
    return verify_bundle(
        Bundle.from_json(data), online=False, expected_challenge=CHALLENGE, at=AT, max_collateral_age=timedelta(days=30)
    )


def _warning(report) -> str:
    """The detail of the bundle.unsigned warning, "" when there is none."""
    return next((c.detail for c in report.checks if c.name == ALTERED and c.label == "WARN"), "")


def _lines(capsys) -> list[str]:
    return [line for line in capsys.readouterr().out.splitlines() if line]


# 1. Fields no signature covers.


def test_the_untouched_bundle_gets_no_new_check(raw):
    report = _report(raw)
    assert report.ok and ALTERED not in [c.name for c in report.checks]


def test_verify_names_the_unsigned_fields_above_the_result(capsys):
    assert main(["verify", str(EXAMPLE), "--challenge", CHALLENGE, *OFFLINE]) == 0
    lines = _lines(capsys)
    assert lines[-1] == "RESULT: VERIFIED"
    assert lines[-2].startswith("NOT SIGNED: ")
    for name in ("environment", "tool", "created_at", "nvidia.mode", "tdx.report_data_hex"):
        assert name in lines[-2]


def test_the_unsigned_fields_are_in_the_json(raw):
    doc = _report(raw).to_json()
    assert "environment" in doc["unsigned"] and doc["verdict"].startswith("VERIFIED")


def _edit_leaf(data: dict, path: tuple, value) -> dict:
    clone = copy.deepcopy(data)
    node = clone
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return clone


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("environment", "kernel"), "6.0.0-edited"),
        (("environment", "python"), "3.99"),
        (("environment", "conf_compute"), "CC State: ON"),
        (("tool", "version"), "9.9.9"),
        (("created_at",), "2026-09-11T23:59:59+00:00"),
        (("collateral", "intel", "fetched_at"), "2026-09-13T00:00:00+00:00"),
    ],
)
def test_an_edited_field_that_still_verifies_is_on_the_list(raw, path, value):
    if path == ("created_at",):  # within the 15 minutes of nvidia.freshness
        value = (datetime.fromisoformat(raw["created_at"]) + timedelta(seconds=60)).isoformat()
    report = _report(_edit_leaf(raw, path, value))
    assert report.ok
    assert any(".".join(path).startswith(name) for name in report.unsigned)


def test_another_gpu_model_in_environment_is_a_warning(raw):
    raw["environment"]["gpus"] = raw["environment"]["gpus"].replace("H100", "B300")
    report = _report(raw)
    assert report.ok
    assert "environment.gpus" in _warning(report) and "B300" in _warning(report) and "GH100" in _warning(report)


def test_another_gpu_count_in_environment_is_a_warning(raw):
    raw["environment"]["gpus"] = "\n".join(raw["environment"]["gpus"].strip().splitlines()[:4])
    assert "environment.gpus lists 4 GPU(s), NVIDIA signed 8" in _warning(_report(raw))


def test_h100_and_h200_share_one_signed_model_so_only_the_list_tells(raw):
    raw["environment"]["gpus"] = raw["environment"]["gpus"].replace("H100", "H200")
    report = _report(raw)
    assert _warning(report) == "" and "environment" in report.unsigned


def test_a_mode_that_hides_the_fabric_is_a_warning(raw):
    raw["nvidia"]["mode"] = "single-gpu"
    report = _report(raw)
    assert report.ok and "nvidia.mode says single-gpu, NVIDIA signed 8 GPU(s)" in _warning(report)


def test_a_report_data_that_is_not_the_signed_one_is_a_warning(raw):
    raw["tdx"]["report_data_hex"] = "00" * 64
    assert "tdx.report_data_hex" in _warning(_report(raw))


@pytest.mark.parametrize("offset", [-1, -2])
def test_an_altered_unsigned_byte_of_the_quote_is_a_warning(raw, offset):
    quote = bytearray(base64.b64decode(raw["tdx"]["quote_b64"]))
    quote[offset] ^= 0x41
    raw["tdx"]["quote_b64"] = base64.b64encode(bytes(quote)).decode()
    report = _report(raw)
    assert report.ok and "quote" in _warning(report)


def test_no_byte_of_the_quote_changes_in_silence(raw):
    """Flip each byte after the QE report: either a check fails, or the quote is seen as altered."""
    quote = base64.b64decode(raw["tdx"]["quote_b64"])
    assert not tdx.parse_quote(quote).unsigned_altered
    for i in range(1218, len(quote)):
        edited = bytearray(quote)
        edited[i] ^= 1
        try:
            parsed = tdx.parse_quote(bytes(edited))
            tdx.verify_signatures(parsed, at=AT)
        except Exception:  # noqa: BLE001, S112  any refusal will do, the CLI reports each one
            continue
        assert parsed.unsigned_altered, f"byte {i} changed in silence"


def test_a_bare_quote_says_it_too(quote_bytes):
    quote = tdx.parse_quote(quote_bytes).raw  # the file goes on with zeros
    edited = quote[:-1] + b"A"
    assert "tdx.unsigned_bytes" not in [c.name for c in verify.verify_quote(quote_bytes, online=False).checks]
    report = verify.verify_quote(edited, online=False)
    assert report.ok and "tdx.unsigned_bytes" in [c.name for c in report.checks if c.label == "WARN"]


# 2. No challenge.


def test_without_a_challenge_the_line_above_says_freshness_was_not_checked(capsys):
    assert main(["verify", str(EXAMPLE), *OFFLINE]) == 0
    lines = _lines(capsys)
    assert lines[-1] == "RESULT: VERIFIED"
    assert lines[-2].startswith("NOT CHECKED: freshness") and "--challenge" in lines[-2]


def test_with_the_challenge_freshness_is_not_mentioned(capsys):
    main(["verify", str(EXAMPLE), "--challenge", CHALLENGE, *OFFLINE])
    assert "NOT CHECKED" not in capsys.readouterr().out


# 3. Empty challenge: what `$(python3 ...)` gives on Windows, where python3 is absent.


@pytest.mark.parametrize("command", ["verify", "selftest"])
@pytest.mark.parametrize("given", [[""], ["  "], []])  # []: Windows PowerShell 5.1 drops an empty argument
def test_an_empty_challenge_is_called_empty(command, given, capsys):
    assert main([command, str(EXAMPLE), "--offline", "--challenge", *given]) == 2
    out, err = capsys.readouterr()
    assert err.startswith("error: empty challenge") and "voltage-verify manifest" in err
    assert len(err.splitlines()) == 1 and "replay" not in out + err


def test_manifest_refuses_an_empty_challenge(tmp_path, capsys):
    out = tmp_path / "manifest.json"
    assert main(["manifest", "--challenge", "", "-o", str(out)]) == 2
    assert capsys.readouterr().err.startswith("error: empty challenge") and not out.exists()


# 5. selftest.


def test_selftest_help_announces_what_it_runs():
    text = " ".join(build_parser().format_help().split())
    assert len(MUTATIONS) == 10 and "check that 10 mutations are rejected" in text
