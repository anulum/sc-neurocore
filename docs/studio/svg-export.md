# SVG Vector Export

Export simulation traces as publication-quality SVG vector graphics.
The SVG includes axes, grid lines, colour-coded state variable traces,
spike markers, a legend, and a model name watermark. Suitable for
LaTeX documents, Inkscape editing, and journal figures.

## Export Formats

The Studio supports three data export formats:

| Format | Button | Contents | Use Case |
|--------|--------|----------|----------|
| **SVG** | SVG | Vector traces with axes and legend | Paper figures, presentations |
| **CSV** | CSV | Full-resolution time, scalar state and drive columns, when available | External tools (MATLAB, R, pandas) |
| **JSON** | JSON | Complete response, including raw availability and display projection metadata | Reproducibility, archival |

The note beside **CSV** and **JSON** tells you when some state went
unrecorded. A table with only `time` and `current` contains no voltage
measurements. If the model records vectors, save **JSON** and read
`raw.vector_states` to recover the samples at each site. Names in
`raw.vector_snapshots_only` identify vectors with just an initial and a
final snapshot. A shorter simulation can bring the series within budget.

CSV writes each recorded scalar sample without fixed decimal rounding.
A large run may exceed the server's raw-data limit
while still returning a reduced trace for display. In that case, **CSV** and
**Compute STA** show the server's explanation and refuse the operation. They
do not substitute display samples for the full trace. Shorten the simulation
or reduce its state count, then run it again to obtain full-resolution data.

**JSON** remains available and preserves the response's `raw.included: false`
declaration and reason. **SVG** remains available as a figure of the display
trace; its plotted vertices are not a full-resolution data export. Older saved
results without a raw-availability block retain their original array exports.

## Frontend SVG Generation

Click the **SVG** button in the header toolbar after running a simulation.
The browser generates the SVG client-side from the current simulation
result — no server round-trip needed.

The generated SVG:

- **800×400** viewport (configurable via API)
- Dark background (`#0d1117`) matching the Studio theme
- 5 horizontal grid lines for visual reference
- Colour-coded polylines: `#4fc3f7` (cyan), `#81c784` (green),
  `#ffb74d` (orange), `#e57373` (red), `#ce93d8` (purple)
- Spike markers as short red vertical lines at the top, and the number of spikes at
  the lower right
- The horizontal axis shows time in milliseconds. The vertical axis shows
  the shared unit when all plotted states declare it. Otherwise it reads
  "State value". No unit conversion takes place.
- Monospace Y-axis tick labels (5 ticks), see [Spikes and axis labels](#spikes-and-axis-labels)
- Legend with colour swatches and variable names
- Model name watermark (top right, subtle)

## Downsampling

For a run with one sample, both the browser and the server draw a four-pixel
square centred on each state value in its trace colour.

The polylines use the display projection. Above 5,000 simulation steps the
server reduces the trace for plotting. Both SVG renderers keep up to 2,000
points per state. For longer display traces they keep the first and last
samples and divide the interior into 999 consecutive intervals. Each interval
contributes its minimum and maximum in time order, or one sample if flat.
This preserves the displayed extremes. Peaks already lost during projection
cannot be recovered from the figure. Use the raw data in a JSON export
for numerical measurements.

## Spikes and axis labels

Both exporters show every spike of the run at its recorded time, also when the
server omits full-resolution state arrays. Spikes that fall into the same pixel column
share one mark, which stands at the first of them. The figure says at its lower right how
many spikes it shows, for example `15 spikes`, or `3333 spikes, 720 marks` when some share
a mark. (Changed on 2026-12-23. Before, a figure held the first 200 spikes only and did not
say so. A figure of a run with more spikes that was exported earlier has to be exported
again.)

The five labels of the state axis stand at the grid lines:

- The largest magnitude decides the form: plain numbers from 0.001 to below 1,000,000,
  a power of ten otherwise. A label has as many decimals as neighbours need to differ,
  at least one, but no more than ten characters. An exact half is rounded away from zero.
- A constant state is drawn in the middle. The axis reaches 5 % of its magnitude, and at
  least 1, to both sides.
- Every finite range is drawn, up to the largest numbers of both signs.

`tests/fixtures/studio_svg_picture_cases.json` lists runs with the marks, the caption, the
labels and the lines that a figure has to show.

## Backend API

For headless/automated export (CLI scripts, CI pipelines, paper builds):

```text
POST /api/export/svg
Content-Type: application/json

{
  "name": "AdExNeuron",
  "params": {},
  "dt": 0.025,
  "duration": 100.0,
  "current": 0.5,
  "protocol": "step"
}
```

The figure says in its `<desc>` element, which is not drawn, which run it shows: the
model, the time step, the seed and the digest of the experiment. The same request
with this seed and `"trial": "replay"` gives the same figure, also for one that was
exported with `"trial": "fresh"`.

The route uses the same experiment resolution and synchronous limits as
`POST /api/models/simulate`. It renders the bounded scalar display projection and
returns `image/svg+xml`. A scripted request must send an origin allowed by
the Studio server. Save the response directly to a file.

```bash
curl -X POST http://localhost:8001/api/export/svg \
  -H "Origin: http://localhost:8001" \
  -H "Content-Type: application/json" \
  -d '{"name":"AdExNeuron","dt":0.025,"duration":100,"current":0.5,"protocol":"step"}' \
  -o adex_trace.svg
```

## Python API

The SVG generator is also available as a Python function:

```python
from sc_neurocore.studio.svg_export import traces_to_svg

svg = traces_to_svg(
    time=[0.1, 0.2, 0.3, 0.4],
    states={"v": [-65.0, -52.0, -58.0, -64.0], "w": [0.0, 0.01, 0.03, 0.02]},
    spikes=[1],
    model_name="AdExNeuron",
    dt=0.1,
    width=800,
    height=400,
    description="AdExNeuron, time step 0.1 ms",
)

with open("figure.svg", "w", encoding="utf-8") as f:
    f.write(svg)
```

Parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `time` | `list[float]` | required | Time points (ms) |
| `states` | `dict[str, list[float]]` | required | State variable traces |
| `spikes` | `list[int]` | `None` | Spike indices into time array; without these and without times the figure states no number of spikes |
| `spike_times_ms` | `list[float]` | `None` | Recorded event times, taking precedence over indices |
| `state_units` | `dict[str, str]` | `None` | Declared unit by state name |
| `model_name` | `str` | `""` | Watermark text (top right) |
| `dt` | `float` | `0.1` | Timestep for spike index fallback |
| `description` | `str` | `""` | What the figure shows, for its `<desc>` element |
| `width` | `int` | `800` | SVG width in pixels |
| `height` | `int` | `400` | SVG height in pixels |

Returns a complete SVG string. Empty data produces a no-data
SVG with "No data" text.

## Editing in Inkscape

The generated SVG uses standard elements (`polyline`, `line`, `text`,
`rect`) with no embedded scripts or fonts. Open in Inkscape to:

- Change colours for journal requirements (e.g. colourblind-safe palette)
- Add annotations or arrows
- Adjust font sizes for specific column widths
- Convert to PDF/EPS for LaTeX `\includegraphics`

## Implementation

- `src/sc_neurocore/studio/svg_export.py` — `traces_to_svg()` generator
- `src/sc_neurocore/studio/api/export.py` — `POST /api/export/svg` endpoint
- `studio/frontend/src/simulationExports.ts` — `simulationSvgText()` renderer
- `tests/test_studio_svg_export.py` — trace and axis tests
- `tests/test_studio_svg_picture_cases.py` — spikes, their number and the labels
