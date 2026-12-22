# Architecture Doctor

Checks of an SNN architecture: coding efficiency, hardware fit and spike health, each with a suggestion.

```python
from sc_neurocore.doctor import diagnose

report = diagnose(layer_sizes=[(64, 32), (32, 10)], target="artix7", bitstream_length=256)
for finding in report.findings:
    print(f"[{finding.severity.value}] {finding.message}")
```

See [Tutorial 56: Architecture Doctor](../tutorials/56_architecture_doctor.md).

::: sc_neurocore.doctor
    options:
      show_root_heading: true
