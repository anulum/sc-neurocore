# Knowledge Distillation — Temporal Spike Transfer

SNN-to-SNN and ANN-to-SNN knowledge transfer with temporal spike alignment.

## TemporalDistillationLoss

Matches per-timestep output distributions from teacher to student, with entropy regularisation to prevent learning erroneous knowledge.

`L_total = α * L_distill + (1-α) * L_task + L_entropy`

Where:

- `L_distill = T² * KL(teacher_soft || student_soft)` — temperature-softened KL divergence, averaged over the steps of the
  student; each step is compared with the same part of the teacher's run
- `L_task = CrossEntropy(student, targets)` — standard task loss (optional)
- `L_entropy = -β * H(student_soft)` — entropy regularisation (prevents collapse)

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `temperature` | 3.0 | Softmax temperature for logit matching |
| `alpha` | 0.5 | Balance: 0=task only, 1=distill only |
| `entropy_weight` | 0.1 | Entropy regularisation strength |

Returns dict: `{'total_loss', 'distill_loss', 'task_loss', 'entropy_loss'}`.

## SelfDistiller — Implicit Teacher

Uses the same model at extended timesteps as implicit teacher. Run model at T_teacher steps (more accurate, slower) to generate soft targets for training at T_student steps (faster, less accurate). `generate_targets` runs the teacher, `student_loss` the student.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `T_teacher` | 32 | Timesteps for teacher pass |
| `T_student` | 8 | Timesteps for student pass |
| `temperature` | 3.0 | Softmax temperature |

## Usage

```python
import numpy as np

from sc_neurocore.distillation import SelfDistiller, TemporalDistillationLoss

rng = np.random.default_rng(0)
teacher_output, student_output = rng.normal(size=(2, 10))  # logits of ten classes
one_hot_labels = np.eye(10)[3]

# Teacher-student distillation
loss_fn = TemporalDistillationLoss(temperature=3.0, alpha=0.7)
result = loss_fn.compute(
    student_logits=student_output,
    teacher_logits=teacher_output,
    targets=one_hot_labels,  # optional
)
print(f"Total: {result['total_loss']:.4f}, Distill: {result['distill_loss']:.4f}")

# Self-distillation
def run(inputs, steps):
    """Return the mean spike count of ten output neurons after a number of steps."""
    return (rng.random((steps, 10)) < inputs).mean(axis=0)


sd = SelfDistiller(T_teacher=32, T_student=8)
rates = np.linspace(0.1, 0.9, 10)
soft_targets = sd.generate_targets(run_fn=run, inputs=rates)
loss = sd.student_loss(run_fn=run, inputs=rates, soft_targets=soft_targets)
```

**Reference:** CVPR 2025 — temporal separation + entropy regularization.

See [Tutorial 76: Knowledge Distillation](../tutorials/76_distillation.md).

::: sc_neurocore.distillation.distill
    options:
      show_root_heading: true
      members:
        - TemporalDistillationLoss
        - SelfDistiller
