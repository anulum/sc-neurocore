<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Studio OpenAPI reference -->

# Studio OpenAPI contract

The Studio backend exposes its HTTP contract through FastAPI at
`/openapi.json`. The version-controlled
[OpenAPI 3.1 document](../_generated/studio_openapi.json) is generated from the
same application factory used by the CLI and production server.

The contract includes every public path, method, operation identifier,
parameter, request body, response schema, and validation schema. CI-facing
checks compare the committed document with the runtime application so route or
schema drift cannot land silently.

Use the method listed for each operation. A local Studio answers `HEAD`
with HTTP 405 on a route that declares only `GET`. It does not start a
download, benchmark or event stream to return headers. A route can
declare its own `HEAD` handler. When Studio enforces route policies, a
`HEAD` request without a matching policy still receives HTTP 403.

The conditionally mounted frontend document at `/` is a UI delivery route, not
an API operation, and is excluded from the schema. This keeps the reference
identical whether or not the ignored production `studio/frontend/dist/` bundle
exists in the checkout.

## Responsibility routers

| Responsibility | Route family |
| --- | --- |
| System and capabilities | `/api/health`, `/api/studio/capabilities*`, operator status |
| Jobs | `/api/studio/jobs*` |
| Recordings and codecs | `/api/recordings*` |
| Audit and evidence | `/api/studio/audit*`, `/api/studio/evidence/bundle` |
| Identity | `/api/studio/auth*`, `/api/studio/identity*` |
| Catalogue and presets | `/api/models*`, `/api/templates*`, `/api/presets*` |
| Simulation and analysis | simulation, analysis, characterisation, network routes |
| Compile and co-simulate | `/api/compile`, `/api/nir/compile`, `/api/ir/*` |
| Synthesis and hardware handoff | `/api/synth*`, `/api/pipeline/run` |
| Design and training | project, graph, training, export, and progress routes |

## Preset action settings

Use `GET /api/presets/{preset_id}/actions` to look up the action IDs and
their request templates. For instance, to change the tuning target in
`POST /api/presets/fpga_precision/default-flow/run`, send this request body.

```json
{
  "action_overrides": {
    "auto_tune_adaptive_precision": {"target_error_percent": 7}
  }
}
```

The same settings work with `actions/execute-all`, `default-flow/run-guarded`
and `default-flow/run-from-contract` under the same preset. Keep the plan
and its fingerprints for a guarded run. For a saved contract, put
`action_overrides` alongside `contract` in the request and leave the
settings in `guarded_run_request_template` empty. Omitting the field or
sending an empty object selects the defaults.

If even one action ID is unknown, Studio returns HTTP 422 before starting
any action. Read the text in `detail` for the unrecognised IDs and the
available choices. When the request body itself has the wrong shape,
`detail` is a list of field errors with a location, message and error type.

## Refresh the reference

Regenerate after an intentional API change.

```bash
PYTHONPATH=src:. .venv/bin/python tools/generate_studio_openapi.py
```

Check the saved reference against the current API without rewriting it.

```bash
PYTHONPATH=src:. .venv/bin/python tools/generate_studio_openapi.py --check
```
