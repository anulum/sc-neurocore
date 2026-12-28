# ODE Equation Editor

The equation editor uses [Monaco](https://microsoft.github.io/monaco-editor/)
(the VS Code engine) with a custom language definition for neuron ODE
equations. Syntax highlighting distinguishes expressions visually; the
simulation/compilation admission checks validate them. Colouring alone does
not establish that a name, function or equation is accepted.

## Language: `sc-ode`

The custom language tokeniser recognises six token categories:

| Category | Colour | Examples |
|----------|--------|----------|
| Derivatives | Blue bold | `dv/dt`, `dw/dt`, `dm/dt`, `dn/dt`, `dh/dt` |
| Parameters | Teal | `E_L`, `tau_m`, `g_Na`, `V_threshold`, `C_m`, `E_K` |
| State variables | Light blue | `v`, `w`, `m`, `h`, `n`, `s`, `u`, `a`, `b` |
| Functions | Yellow | `exp`, `sqrt`, `tanh`, `abs`, `log`, `sin`, `cos`, `pow`, `min`, `max`, `sign`, `heaviside`, `sigmoid` |
| Directives | Purple | `threshold:`, `reset:` |
| Comments | Green | `# ...` |

Numbers, operators (`+`, `-`, `*`, `/`, `**`, `>=`, `<=`), and
parentheses are styled with standard editor colours.

## Theme: `sc-ode-dark`

A dark theme (`#0d1117` background) matching the Studio's colour palette.
The theme is registered automatically when the editor mounts — no user
configuration needed.

## Writing Equations

The editor expects one ODE per line in the form `dX/dt = ...`, followed
by `# threshold:` and `# reset:` directives:

```text
dv/dt = -(v - E_L) / tau_m + I / C_m
# threshold: v >= V_threshold
# reset: v = E_L
```

Multi-variable models work the same way:

```text
# Adaptive Exponential (AdEx)
dv/dt = -(v - E_L) / tau_m + delta_T * exp((v - V_T) / delta_T) / tau_m - w / C_m + I / C_m
dw/dt = a * (v - E_L) / tau_w - w / tau_w
# threshold: v >= V_threshold
# reset: v = V_reset; w = w + b
```

Each text is read whole or refused with a reason; no part of it is left out.
A variable has one equation and at most one reset. Reset rules are
assignments `name = expression`, separated by semicolons, so write
`w = w + b` and not `w += b`. A reset assigns only a variable that has an
equation or a start value. `I` is the input current, and no parameter or
variable may take that name. A parameter may not have the name of a variable
either, because an equation reads only one value under a name.

## Which Steps Count as a Spike

The threshold is checked once after every step. A model with a reset leaves the
threshold on the same step, so each such step is one spike. A model without a
reset, such as Hodgkin-Huxley or FitzHugh-Nagumo, stays above its threshold for
many steps in one spike. The line `# detection:` says how these are counted:

```text
dv/dt = v - v**3 / 3 - w + I
dw/dt = 0.08 * (v + 0.7 - 0.8 * w)
# threshold: v > 1.0
# reset: (none)
# detection: crossing
```

| Rule | What counts |
|------|-------------|
| `level` | every step on which the threshold holds |
| `crossing` | a step on which the threshold holds and did not hold on the step before |

By `level`, half the time step doubles the number of spikes of a model without a
reset. By `crossing` it stays the same. A state that begins above the threshold
has not crossed it.

The Hodgkin-Huxley and FitzHugh-Nagumo templates count by `crossing`, every other
template by `level`. Equations that you write yourself count by `level` until the
text says otherwise. So does a project, a session or a replay pack that was saved
before there was a choice, which keeps its results. The editor shows the rule of
such a model without a reset; change the line to count its crossings.

`crossing` beside a reset is refused, because it would have no effect there. The
rule goes with the equations into every run and analysis, the precision
comparison, the compiled module, exports, replay packs and share links. The typed
compiler in the **IR** tab has an **Event detection** setting of its own; a template
sets it to the template's rule.

## Parameter Recognition

The tokeniser matches common neuroscience parameter naming conventions:

- `E_*` — reversal potentials (E_L, E_Na, E_K, E_syn)
- `g_*` — conductances (g_Na, g_K, g_L, g_syn)
- `tau_*` — time constants (tau_m, tau_w, tau_syn)
- `V_*` — voltage thresholds/references (V_threshold, V_reset, V_T)
- `C_m` — membrane capacitance
- `I_*` — current sources (I_ext, I_syn)
- `alpha_*`, `beta_*` — rate constants for Hodgkin-Huxley gating

Any parameter not in the built-in list still gets default styling —
the tokeniser doesn't reject unknown names.

## What Is Read From the Text

Every line counts as an equation unless it is empty or begins with `#`. The
note below the editor says where the text and the next run part:

- **A line that is not an equation**, such as `dw/dT = -w`, is named by its
  place and quoted. Nothing is run, compiled, exported or saved until it is
  corrected or begins with `#`. The same holds for a text without any equation.
- **A second line for one variable, for the threshold, the reset or the detection**
  is named as well, and holds up the same work until each has one.
- **A detection that is neither `level` nor `crossing`**, or `crossing` beside a
  reset, holds up the same work too.
- **A rule the text does not state** still applies as it was before, and the
  note shows it. Write `# threshold: (none)` or `# reset: (none)` to remove it, and
  `# detection: level` to go back to counting every step.

Remarks are for the person at the editor. A project or session keeps the
equations, the threshold, the reset and the detection, not the remarks and blank
lines around them. Opening a project shows that project's own text and ends an unsaved one.

A project that a script has written may hold a line break inside an equation, a
threshold or a reset. Earlier versions may have used only the first line of such
a text; two equations in one entry, for example, ran as one. The Studio neither
splits nor joins it, since that would change the result without a word. The note
quotes the text, and it is held up like a line that is not an equation until you
edit it. Each line then counts by itself: keep both equations, or remove the
second to run what ran before. The stored revision stays as it is.

## Undo and Redo

**Ctrl+Z** and **Ctrl+Y** (or **Ctrl+Shift+Z**) in the editor go back and forth
through the changes to the equations. Saving a project keeps this history.
Opening a project, another revision of it, a saved session, a template or an
example begins a new one: undo changes only the equations, so a text from before
would run with the parameters and the start of the work that is open now.

A template or an example replaces the equations. If you have typed some and not
saved them to a project or a session, the Studio asks first: keep them, save them
to a project and go on, or open it without saving. An edit that you have taken
back does not count.

## Editor Configuration

The Monaco instance is configured for equation editing:

| Setting | Value | Why |
|---------|-------|-----|
| Height | 180px | Fits 6–8 equations without scroll |
| Line numbers | Off | Equations, not code |
| Minimap | Off | Too small to be useful |
| Word wrap | On | Long equations stay visible |
| Scrollbar | Hidden | Clean appearance |
| Folding | Off | Flat structure |
| Suggestions | Off | No autocomplete (parameters are model-specific) |

## Switching Between Modes

The Studio has two input modes:

1. **Model browser** — select from the current catalogue of neuron models,
   adjust parameters with sliders
2. **ODE mode** — write custom equations in the Monaco editor

Use the **Models / ODE** source switch. The modes have different capability
and numerical contracts; not every analysis is offered for both. Phase/ISI
views depend on returned state/spike data, characterisation is model-only,
and precision/IR-inspector views are offered in ODE mode. Read
[Experiments and analysis](manual/experiments.md) and the
[compiler limitation](manual/hardware.md#custom-equations-and-the-compiler-inspector)
before treating an ODE run as hardware evidence.

## Implementation

- `studio/frontend/src/ode-language.ts` — language ID, tokeniser, theme
- `studio/frontend/src/components/EquationEditor.tsx` — Monaco wrapper
- `studio/frontend/src/studioEquationText.ts` — reads the text and refuses what is not an equation
- `studio/frontend/src/studioTypedEquations.ts` — hands a typed text to the store
- `studio/frontend/src/components/EquationTextNote.tsx` — the note below the editor
- Language registration happens once via `beforeMount` callback
