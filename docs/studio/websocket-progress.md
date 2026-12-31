# WebSocket Progress Streaming

Long-running Studio operations (characterisation, heatmap, model scan)
stream progress updates via WebSocket. A progress bar appears in the UI
showing the current step, percentage, and description.

## Supported Operations

| Operation | Steps | Typical Duration | What It Does |
|-----------|:-----:|:----------------:|-------------|
| `characterize` | ~50 | 5-30s | f-I curve (20 pts) + sensitivity (first 15 params × 2) |
| `heatmap` | N×M | 10-60s | Two-parameter sweep (e.g. 15×15 = 225 sims) |
| `scan` | One per model | 30-120s | Classify all runtime catalogue entries by firing pattern |

## Protocol

Connect via WebSocket to `/ws/progress`, authenticate when route-policy
enforcement is enabled, send a JSON request, and receive progress frames:

```text
Client → Server: {"op": "characterize", "config": {"name": "AdExNeuron", "current": 15.0}}

Server → Client: {"type": "progress", "step": "trace", "pct": 0, "msg": "Running default simulation"}
Server → Client: {"type": "progress", "step": "fi_curve", "pct": 5, "msg": "f-I curve 1/20"}
Server → Client: {"type": "progress", "step": "fi_curve", "pct": 10, "msg": "f-I curve 2/20"}
...
Server → Client: {"type": "progress", "step": "sensitivity", "pct": 60, "msg": "Sensitivity 3/15: tau_m"}
...
Server → Client: {"type": "complete", "pct": 100, "result": {...}}
```

Studio rejects handshakes whose `Origin` header is not in the configured
WebSocket allow-list. When `SC_NEUROCORE_STUDIO_ENFORCE_ROUTE_POLICIES=true`,
the same `studio.websocket.progress` policy gate used by preflight and audit
requires an authenticated principal before the socket is accepted.

Non-browser clients can send `Authorization: Bearer <token>` during the
handshake. Browser clients cannot set custom WebSocket headers, so the frontend
sends the current browser-session bearer token as a WebSocket subprotocol:

```text
studio-auth, studio-bearer.<token>
```

The backend selects `studio-auth` on accepted browser-session handshakes and
never requires tokens in query strings.

## Message Types

| Type | Fields | Meaning |
|------|--------|---------|
| `progress` | pct, step, msg | Operation in progress |
| `complete` | pct=100, result | Operation finished successfully |
| `error` | msg, optional detail | Operation failed |
| `heartbeat` | — | Connection alive, worker still running |

A refused characterisation or heatmap ends with an `error` frame whose `detail`
is the one that the HTTP route answers for the same request: the model, the
`field` and the `reason`. A configuration with a wrong field is answered with
`Invalid request`, and its `detail` names the first wrong `field` and the
`reason`; the refused value itself is not repeated.

A catalogue seed outside its declared range returns a terminal error with the
accepted integer bounds in `msg`. The message uses the model's declaration.

If the worker stops before it can deliver a result, the server sends a
terminal error and closes the connection with code `1011`.

## Frontend Integration

The progress bar appears below the header when `isSimulating` is true
and `progressMsg` is non-empty. It shows:

- Current step description (e.g. "f-I curve 12/20")
- Percentage bar (0-100%)
- Percentage number

When WebSocket is unavailable, browser characterisation uses its HTTP endpoint
without progress. The workbench submits heatmaps as background analysis jobs.
If the browser is authenticated, the WebSocket connection carries the same
session token through the `studio-bearer.<token>` subprotocol.

## API

### WebSocket: /ws/progress

**Request:**

```json
{
  "op": "characterize",
  "config": {
    "name": "AdExNeuron",
    "params": {"a": 4.0, "b": 0.0805},
    "current": 15.0,
    "duration": 200.0,
    "dt": 0.1
  }
}
```

**Operations:**

- `characterize` — full model characterisation with f-I + sensitivity
- `heatmap` — 2D parameter sweep (requires `param_x`, `param_y`, `x_min`/`x_max`/`x_steps`, `y_min`/`y_max`/`y_steps` in config)
- `scan` — scan the runtime catalogue (no config needed)

`characterize` and `heatmap` need the `name` of a catalogue model in their
config. `model_name` is accepted for it as well.

Characterisation reports state ranges from the full baseline trace. A
sensitivity row is `refused` when a relative parameter perturbation exceeds
the finite floating-point range. The result keeps the representable side
and explains why the rate change is unavailable. The HTTP characterisation
route reports the same result.

The sensitivity varies the parameters of the request in their order and stops
after 15. `sensitivity_untried` names the parameters behind them, and the domain
of the result is `partial` while there are any, so a ranking of 15 parameters is
not read as a ranking of all. Name the parameters of interest first, or send
only those, to have them varied.

The scan applies the same per-model and total work limits as the HTTP
catalogue scan. A bounded worker loads the catalogue and checks its cost.
The connection may emit a heartbeat while those checks run. An over-budget
scan returns an error with
`recommended_route` set to `POST /api/models/scan/jobs` and closes with
code 1008 before emitting progress. If the catalogue cannot be read, the
stream returns `Progress operation failed`, closes the connection and
releases its worker slot.

### Heatmap grid and refusals

For a streamed heatmap, use `name` or `model_name` to choose the catalogue
model. The grid uses the selected `protocol` and `current`, plus
`frequency_hz` for a sine drive. A completed heatmap returns
`rates[y_index][x_index]` in the same order as the HTTP and job results.
A measured 0 Hz records a simulation with no spikes.

If a grid point is refused or fails, the operation sends a terminal error.
The detail gives the total number of requested and failed points, the
failure rate and the first eight failed coordinates in row-major order, each
with the `reason` of the model or the equation. The same details accompany an
HTTP heatmap refusal. Invalid axes return an error before simulation starts, and
so does an axis whose bounds are equal, unless it has one step only.

Heatmap current, duration, timestep and grid limits must fit finite
floating-point numbers. A value outside that range returns an
`Invalid request` error before simulation and closes the connection with
code `1008`.

## Implementation

The backend runs the long operation in a daemon thread, pushing progress
messages to a `queue.Queue`. The async WebSocket handler polls the queue
and forwards messages to the client. This avoids blocking the event loop
while the CPU-intensive simulation runs.

```text
Client ←WebSocket→ AsyncIO handler ←Queue→ Daemon thread (simulation)
```
