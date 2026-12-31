# Bundle format `voltage-verify-bundle/1`

A bundle is one JSON document. Keys are sorted when written; readers must not rely on order.

```json
{
  "format": "voltage-verify-bundle/1",
  "tool": {"name": "voltage-verify", "version": "0.1.0"},
  "created_at": "2026-09-12T01:02:03+00:00",
  "manifest": {
    "format": "voltage-verify-manifest/1",
    "created_at": "2026-09-12T00:58:11+00:00",
    "challenge": "<64 hex chars, chosen by the verifier>",
    "workload": {
      "image": {"reference": "ghcr.io/you/app:1.4.2", "digest": "sha256:<64 hex>"},
      "artifacts": [{"name": "model.safetensors", "sha256": "<64 hex>", "size": 123456}],
      "extra": {"any": "string"}
    },
    "statement": "free text or null"
  },
  "commitments": {"sha256": "<64 hex>", "sha512": "<128 hex>"},
  "tdx": {"quote_b64": "<base64 of the raw quote, padding removed>", "report_data_hex": "<128 hex>"},
  "nvidia": {
    "mode": "single-gpu | multi-gpu-ppcie",
    "nras": [["JWT", "<overall>"], {"REMOTE_GPU_CLAIMS": [["JWT", "<verifier>"], {"GPU-0": "<jwt>"}]}],
    "jwks": {"keys": [ ... ]}
  },
  "collateral": {
    "intel": {
      "tcb_info": {"kind": "tcb_info", "body": "<exact PCS response>", "issuer_chain_pem": "<PEM chain>"},
      "qe_identity": {"kind": "qe_identity", "body": "<exact PCS response>", "issuer_chain_pem": "<PEM chain>"},
      "pck_crl_pem": "<PEM CRL or null>",
      "root_crl_der_b64": "<base64 DER CRL or null>",
      "fetched_at": "2026-09-12T01:02:00+00:00"
    }
  },
  "environment": {"kernel": "...", "gpus": "...", "conf_compute": "..."}
}
```

## Commitments

`canonical = JSON(manifest)` with keys sorted by code point, separators `,` and `:` with no
spaces, UTF-8, non-ASCII characters kept as is, no floats anywhere. This matches RFC 8785 for
the value types a manifest contains.

* `commitments.sha256 = SHA-256(canonical)`, hex. This is the NVIDIA nonce: the GPU signs its
  report over it, and NRAS returns it in every token as `eat_nonce`.
* `commitments.sha512 = SHA-512(canonical)`, hex. This is the TDX `report_data`: written to
  the configfs TSM `inblob`, returned verbatim at byte offset 568 of the quote.

A verifier recomputes both from `manifest` and ignores the stored values except to flag a
mismatch. Everything binding is inside the signed evidence.

## Optional: a health report under the commitments

Since 0.4.0 a manifest may carry one more key, written by `manifest --health health.json`:

```json
"health": {"schema": "voltage-verify/health/1", "sha256": "<64 hex>"}
```

`sha256` is the SHA-256 of the health report (`voltage-verify health -o`) in the canonical
form above; a report holds no float, and `health -o` writes exactly those bytes. The key is
part of the manifest, hence of both commitments. The report itself is not in the bundle: pass
it to `verify --health`, which recomputes its digest (`health.report`). A manifest without the
key is unchanged, and versions before 0.4.0 ignore the key.

## Why the collateral travels with the bundle

Intel's TCB info and QE identity are re-issued regularly and NVIDIA rotates its JWKS keys
within days. A bundle verified six months later would otherwise fail for reasons unrelated
to the evidence. The embedded copies are signed by Intel (ECDSA P-256 over the exact response
body, issuer chain to the pinned Intel SGX Root CA) and by NVIDIA (x5c chain in the JWKS),
so `verify --offline` still ends at a hardware vendor's key. Offline, that collateral must also
be recent: at most 30 days old by default, judged on the issue dates Intel signed, and an
older one is accepted only with an explicit `--max-collateral-age DAYS`. `verify` without
`--offline` refetches Intel's collateral and reports which source it used. NVIDIA signing keys always come
from the embedded JWKS (since 0.2.1), through a pinned NRAS intermediate. Only online with
`--trust-live-intermediates` is NVIDIA's live JWKS fetched, to learn the intermediates it
presents after a rotation, and never to supply a key.

## Compatibility rules

* A reader must reject any `format` it does not know.
* Fields may be added in later minor formats; unknown fields are ignored.
* The tokens in `nras` are stored exactly as NVIDIA returns them, in the layout of its Python SDK,
  so any change in that layout shows up as a verification failure rather than a silent
  reinterpretation. The first element is a local envelope signed with a public constant: it proves
  nothing and no check reads it.
* The claims version is the one NVIDIA signed in the verifier token, `x-nvidia-ver`: 2.0, or 4.0
  for the drivers released with CUDA 13.5 and later. Reading 4.0 takes voltage-verify 0.6.0 or
  later. A version the reader has no policy for must be refused.

## Fields no signature covers

`environment`, `tool`, `created_at`, `nvidia.mode`, `tdx.report_data_hex` and
`collateral.intel.fetched_at` are written by the machine that made the bundle and signed by nobody.
`created_at` must be within 15 minutes of the time NVIDIA signed (`nvidia.freshness`). Since 0.6.1
`verify` lists these fields above `RESULT: VERIFIED` (`unsigned` in `--json`), and warns
(`bundle.unsigned`) when one contradicts the signed evidence: another GPU model or number, a mode
that does not fit the number of GPUs, another report_data, or edited bytes around the certificates of
the quote. The verdict and the exit code do not change. The unused keys of the embedded JWKS, the
line breaks of the certificates and the text labels around the NVIDIA tokens are not signed either;
they carry no fact.
