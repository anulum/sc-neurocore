# Streaming Server

An HTTP/JSON server that runs a network one time step per request.

- `SpikeServer` accepts input currents with `POST /step` and returns the output spikes. `POST /reset`
  starts again and `GET /info` describes the network. It binds to the loopback address; any other address needs an
  `auth_token`.
- Every answer is strict JSON. A step whose result is infinite or not a number is answered with status 500 and a
  sentence that says so; the network has then taken the step, and `POST /reset` starts it again.

```python
from sc_neurocore.network import Network, Population
from sc_neurocore.serve import SpikeServer

server = SpikeServer(Network(Population("AdExNeuron", n=3, label="input")), port=8001)
print(server.step({"input": [1.0, 0.0, 0.5]}))
# server.start() listens until the process ends; start(blocking=False) returns at once.
```

::: sc_neurocore.serve
    options:
      show_root_heading: true
