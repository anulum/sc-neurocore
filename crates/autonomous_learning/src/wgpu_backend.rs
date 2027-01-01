// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Autonomous learning WGPU backend

use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;
use std::sync::OnceLock;
use wgpu::util::DeviceExt;

struct WgpuContext {
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    /// Largest vector of a layer that the adapter takes, in bytes.
    storage_bytes: u64,
}

static WGPU_CONTEXT: OnceLock<Option<WgpuContext>> = OnceLock::new();

/// Largest storage binding that a layer asks for, whatever the adapter offers.
const LARGEST_BINDING: u64 = 1024 * 1024 * 1024;

/// Variable that admits a driver which computes on the processor, with the value `1`.
const SOFTWARE_VARIABLE: &str = "SC_NEUROCORE_WGPU_SOFTWARE";

/// Return the device that all layers of the process share, or `None` without an adapter.
///
/// The first call decides for the process. A driver that computes on the
/// processor is refused unless `SC_NEUROCORE_WGPU_SOFTWARE=1` asks for it, so that
/// nobody takes one for a graphics processor.
fn context() -> Option<&'static WgpuContext> {
    WGPU_CONTEXT
        .get_or_init(|| {
            let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
            instance_descriptor.backends = wgpu::Backends::all();
            let instance = wgpu::Instance::new(instance_descriptor);

            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                }))
                .ok()?;
            if adapter.get_info().device_type == wgpu::DeviceType::Cpu
                && std::env::var_os(SOFTWARE_VARIABLE).is_none_or(|value| value != "1")
            {
                return None;
            }

            let offered = adapter.limits();
            let mut limits = wgpu::Limits::downlevel_defaults();
            limits.max_storage_buffers_per_shader_stage = 16;
            limits.max_compute_workgroups_per_dimension = GROUPS_PER_ROW;
            limits.max_storage_buffer_binding_size =
                offered.max_storage_buffer_binding_size.min(LARGEST_BINDING);
            limits.max_buffer_size = offered.max_buffer_size.min(LARGEST_BINDING);
            let storage_bytes = limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size);

            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("Zenith WGPU Singleton Context"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    ..Default::default()
                }))
                .ok()?;

            Some(WgpuContext {
                device: std::sync::Arc::new(device),
                queue: std::sync::Arc::new(queue),
                storage_bytes,
            })
        })
        .as_ref()
}

/// Bytes that one vector of a layer may have on the adapter of this process, 0 without one.
pub fn storage_bytes() -> u64 {
    context().map_or(0, |ctx| ctx.storage_bytes)
}

/// Rules that one work group steps, as `@workgroup_size` in `shaders/plasticity.wgsl` says.
const RULES_PER_GROUP: u32 = 256;

/// Work groups in one row of a dispatch, the width by which the shader counts its rows.
const GROUPS_PER_ROW: u32 = 65_535;

/// Columns and rows of work groups that step `count` rules, each at least once.
///
/// The numbers are whole: a count above 2^24 has no exact 32-bit floating-point
/// value, and a rounded one leaves the last rules without a step.
fn work_groups(count: u32) -> (u32, u32) {
    let groups = count.div_ceil(RULES_PER_GROUP);
    (groups.min(GROUPS_PER_ROW), groups.div_ceil(GROUPS_PER_ROW))
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WgpuRuleParams {
    pub rule_type: u32,
    pub a_plus: f32,
    pub a_minus: f32,
    pub tau_plus: f32,
    pub tau_minus: f32,
    pub dt: f32,
    pub count: u32,
    pub seed: u32,

    pub param_c: f32, // tau_e (R-STDP / ELIGENT)
    pub param_d: f32, // target_sum_weights (ELIGENT)
    pub step_counter: u32,
    pub _pad1: u32,
}

pub struct WgpuRuleLayer {
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    compute_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,

    weights_buf: wgpu::Buffer,
    pre_trace_buf: wgpu::Buffer,
    post_trace_buf: wgpu::Buffer,
    pre_probs_buf: wgpu::Buffer,
    post_probs_buf: wgpu::Buffer,
    param_extra_buf: wgpu::Buffer,
    param_extra2_buf: wgpu::Buffer,
    param_extra3_buf: wgpu::Buffer,
    rewards_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,

    pub count: u32,
    pub rule_type: u32,
    pub a_plus: f32,
    pub a_minus: f32,
    pub tau_plus: f32,
    pub tau_minus: f32,
    pub param_c: f32,
    pub param_d: f32,
    seed_offset: u32,
    step_counter: u32,
    rewards_nonzero: bool,
}

impl WgpuRuleLayer {
    // The constructor mirrors the fixed WGSL parameter block; collapsing these
    // independent rule constants would obscure the C-ABI-to-shader mapping.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        count: usize,
        rule_type: u32,
        initial_weight: f32,
        a_plus: f32,
        a_minus: f32,
        tau_plus: f32,
        tau_minus: f32,
        param_c: f32,
        param_d: f32,
    ) -> Option<Self> {
        let parameters = [
            initial_weight,
            a_plus,
            a_minus,
            tau_plus,
            tau_minus,
            param_c,
            param_d,
        ];
        let storage_bytes = count.checked_mul(std::mem::size_of::<f32>())?;
        if count == 0
            || count > u32::MAX as usize
            || storage_bytes > 1024 * 1024 * 1024
            || rule_type > 3
            || parameters.iter().any(|value| !value.is_finite())
            || !(0.0..=1.0).contains(&initial_weight)
            || a_plus < 0.0
            || a_minus < 0.0
            || tau_plus <= 0.0
            || tau_minus <= 0.0
            || param_c <= 0.0
            || param_d < 0.0
        {
            return None;
        }
        let ctx = context()?;
        if storage_bytes as u64 > ctx.storage_bytes {
            return None;
        }
        // Natively, wgpu bindings (Device/Queue) are internally Arc-wrapped handles so cloning is virtually free
        let device = ctx.device.clone();
        let queue = ctx.queue.clone();

        let wgsl_source = include_str!("shaders/plasticity.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Plasticity WGSL Kernel"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(wgsl_source)),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Plasticity BindGroup"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Plasticity Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Plasticity Compute Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let create_storage_buf = |device: &wgpu::Device, contents: &[f32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(contents),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
        };

        // Initialise per-rule state arrays to match CPU and Torch constructors.
        let zeros = vec![0.0f32; count];
        let param_extra2_val = if rule_type == 0 {
            initial_weight
        } else if rule_type == 3 {
            0.5f32
        } else {
            0.0f32
        };
        let param_extra2_init = vec![param_extra2_val; count];
        let param_extra3_val = if rule_type == 0 { 1.0f32 } else { 0.0f32 };
        let param_extra3_init = vec![param_extra3_val; count];

        let weights_buf = create_storage_buf(&device, &vec![initial_weight; count]);
        let pre_trace_buf = create_storage_buf(&device, &zeros);
        let post_trace_buf = create_storage_buf(&device, &zeros);
        let pre_probs_buf = create_storage_buf(&device, &zeros);
        let post_probs_buf = create_storage_buf(&device, &zeros);
        let param_extra_buf = create_storage_buf(&device, &zeros);
        let param_extra2_buf = create_storage_buf(&device, &param_extra2_init);
        let param_extra3_buf = create_storage_buf(&device, &param_extra3_init);
        let rewards_buf = create_storage_buf(&device, &zeros);
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: std::mem::size_of::<WgpuRuleParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cached Plasticity BindGroup"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pre_trace_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: post_trace_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pre_probs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: post_probs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: param_extra_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: param_extra2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: param_extra3_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: rewards_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        Some(Self {
            weights_buf,
            pre_trace_buf,
            post_trace_buf,
            pre_probs_buf,
            post_probs_buf,
            param_extra_buf,
            param_extra2_buf,
            param_extra3_buf,
            rewards_buf,
            params_buf,

            device,
            queue,
            compute_pipeline,
            bind_group,
            count: count as u32,
            rule_type,
            a_plus,
            a_minus,
            tau_plus,
            tau_minus,
            param_c,
            param_d,
            seed_offset: 42,
            step_counter: 0,
            rewards_nonzero: false,
        })
    }

    /// Set the base seed without rewinding this layer's independent step counter.
    pub fn set_deterministic_mode(&mut self, seed: u32) {
        self.seed_offset = seed;
    }

    /// Advance every rule by one step.
    ///
    /// The answer is `false` when an argument was refused; nothing has changed then.
    pub fn step(
        &mut self,
        pre_probs: &[f32],
        post_probs: &[f32],
        rewards: &[f32],
        dt: f32,
    ) -> bool {
        let count = self.count as usize;
        let invalid_prob = |value: &f32| !value.is_finite() || !(0.0..=1.0).contains(value);
        if !dt.is_finite()
            || dt <= 0.0
            || pre_probs.len() != count
            || post_probs.len() != count
            || (!rewards.is_empty() && rewards.len() != count)
            || pre_probs.iter().any(invalid_prob)
            || post_probs.iter().any(invalid_prob)
            || rewards.iter().any(|reward| !reward.is_finite())
        {
            return false;
        }
        self.queue
            .write_buffer(&self.pre_probs_buf, 0, bytemuck::cast_slice(pre_probs));
        self.queue
            .write_buffer(&self.post_probs_buf, 0, bytemuck::cast_slice(post_probs));
        let clear_rewards = if !rewards.is_empty() {
            self.queue
                .write_buffer(&self.rewards_buf, 0, bytemuck::cast_slice(rewards));
            self.rewards_nonzero = true;
            false
        } else if self.rewards_nonzero {
            self.rewards_nonzero = false;
            true
        } else {
            false
        };

        let params = WgpuRuleParams {
            rule_type: self.rule_type,
            a_plus: self.a_plus,
            a_minus: self.a_minus,
            tau_plus: self.tau_plus,
            tau_minus: self.tau_minus,
            dt,
            count: self.count,
            seed: self.seed_offset,
            param_c: self.param_c,
            param_d: self.param_d,
            step_counter: self.step_counter,
            _pad1: 0,
        };
        self.step_counter = self.step_counter.wrapping_add(1);

        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        if clear_rewards {
            encoder.clear_buffer(&self.rewards_buf, 0, None);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.compute_pipeline);
            cpass.set_bind_group(0, &self.bind_group, &[]);
            let (workgroups_x, workgroups_y) = work_groups(self.count);
            cpass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
        }

        self.queue.submit(Some(encoder.finish()));

        // Wait for execution to finish
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        true
    }

    /// Zero the plasticity traces without changing the learned weights.
    ///
    /// Mirrors the `PlasticityRule::reset` contract used by the CPU and Torch
    /// backends: pre/post traces, eligibility or BCM activity average
    /// (`param_extra`), and stale rewards are cleared; BCM resets `theta_m`
    /// (`param_extra2`) to `0.5`; ELIGENT retains its learned `weight`,
    /// `sum_weights` (`param_extra2`), and adaptive `threshold` (`param_extra3`).
    pub fn reset(&mut self) {
        let count = self.count as usize;
        let zeros = vec![0.0f32; count];
        self.queue
            .write_buffer(&self.pre_trace_buf, 0, bytemuck::cast_slice(&zeros));
        self.queue
            .write_buffer(&self.post_trace_buf, 0, bytemuck::cast_slice(&zeros));
        self.queue
            .write_buffer(&self.param_extra_buf, 0, bytemuck::cast_slice(&zeros));
        self.queue
            .write_buffer(&self.rewards_buf, 0, bytemuck::cast_slice(&zeros));
        self.rewards_nonzero = false;

        if self.rule_type == 3 {
            let extra2 = vec![0.5f32; count];
            self.queue
                .write_buffer(&self.param_extra2_buf, 0, bytemuck::cast_slice(&extra2));
        } else if self.rule_type != 0 {
            self.queue
                .write_buffer(&self.param_extra2_buf, 0, bytemuck::cast_slice(&zeros));
            self.queue
                .write_buffer(&self.param_extra3_buf, 0, bytemuck::cast_slice(&zeros));
        }

        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Replace all weights after the caller has validated length and domain.
    pub fn set_weights(&mut self, weights: &[f32]) -> bool {
        if weights.len() != self.count as usize
            || weights
                .iter()
                .any(|weight| !weight.is_finite() || !(0.0..=1.0).contains(weight))
        {
            return false;
        }
        self.queue
            .write_buffer(&self.weights_buf, 0, bytemuck::cast_slice(weights));
        if self.rule_type == 0 {
            self.queue
                .write_buffer(&self.param_extra2_buf, 0, bytemuck::cast_slice(weights));
        }
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        true
    }

    pub fn get_weights(&self) -> Option<Vec<f32>> {
        let size = (self.count as usize * std::mem::size_of::<f32>()) as u64;
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&self.weights_buf, 0, &staging_buf, 0, size);
        self.queue.submit(Some(encoder.finish()));

        let buffer_slice = staging_buf.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });

        self.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        receiver.recv().ok()?.ok()?;

        let data = buffer_slice.get_mapped_range();
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging_buf.unmap();
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::WgpuRuleLayer;

    // The production path takes Mesa's software Vulkan driver here, admitted by the
    // variable that a user would set. `VK_DRIVER_FILES` names the driver where the
    // host has a graphics processor too.
    fn software_context() {
        static ADMITTED: std::sync::Once = std::sync::Once::new();
        ADMITTED.call_once(|| std::env::set_var(super::SOFTWARE_VARIABLE, "1"));
        let context = super::context().expect("software Vulkan adapter required by this test");
        let info = context.device.adapter_info();
        assert_eq!(info.device_type, wgpu::DeviceType::Cpu, "{info:?}");
        assert_eq!(super::storage_bytes(), context.storage_bytes);
        assert!((1..=super::LARGEST_BINDING).contains(&context.storage_bytes));
    }

    #[test]
    #[ignore = "requires explicit software Vulkan adapter execution"]
    fn a_layer_larger_than_a_binding_is_refused() {
        software_context();
        let fits = (super::storage_bytes() / 4) as usize;
        assert!(WgpuRuleLayer::new(fits + 1, 1, 0.5, 0.01, 0.01, 20.0, 20.0, 20.0, 1.0).is_none());
    }

    #[test]
    #[ignore = "requires explicit software Vulkan adapter execution"]
    fn stochastic_gpu_has_no_previous_post_next_pre_alias() {
        software_context();
        let mut layer = WgpuRuleLayer::new(1024, 1, 0.5, 0.01, 0.012, 20.0, 20.0, 20.0, 1.0)
            .expect("explicit WGPU gate requires an available adapter");
        let zero = vec![0.0; 1024];
        let half = vec![0.5; 1024];
        layer.step(&zero, &half, &zero, 1.0);
        layer.step(&half, &zero, &zero, 1.0);
        let depressed = layer
            .get_weights()
            .unwrap()
            .iter()
            .filter(|&&w| w < 0.5)
            .count();
        // Independent Bernoulli(1/2) pairs give about 1/4, whereas the old
        // exact channel alias gave about 1/2. Wide bounds, fixed seed.
        assert!(
            (150..360).contains(&depressed),
            "correlated channel pair count: {depressed}"
        );
    }

    #[test]
    #[ignore = "requires explicit software Vulkan adapter execution"]
    fn repeated_gpu_seed_configuration_preserves_step_progress() {
        software_context();
        let mut left = WgpuRuleLayer::new(256, 1, 0.5, 0.01, 0.012, 20.0, 20.0, 20.0, 1.0).unwrap();
        let mut right =
            WgpuRuleLayer::new(256, 1, 0.5, 0.01, 0.012, 20.0, 20.0, 20.0, 1.0).unwrap();
        left.set_deterministic_mode(97);
        let half = vec![0.5; 256];
        let zero = vec![0.0; 256];
        for _ in 0..5 {
            right.set_deterministic_mode(97);
            left.step(&half, &half, &zero, 1.0);
            right.step(&half, &half, &zero, 1.0);
            assert_eq!(left.get_weights(), right.get_weights());
        }
    }

    #[test]
    fn every_rule_belongs_to_a_work_group() {
        let row = super::GROUPS_PER_ROW * super::RULES_PER_GROUP;
        let largest = (super::LARGEST_BINDING / 4) as u32;
        for count in [1, 256, 257, row, row + 1, 16_777_217, 100_000_001, largest] {
            let (columns, rows) = super::work_groups(count);
            // The shader numbers the rules along full rows of 65535 groups.
            let width = if rows == 1 {
                columns * super::RULES_PER_GROUP
            } else {
                row
            };
            let reached = rows * width;
            assert!(
                reached >= count && reached - count < width,
                "{count}: {columns} by {rows}"
            );
        }
        assert_eq!(super::work_groups(257), (2, 1));
        assert_eq!(super::work_groups(row + 1), (65_535, 2));
    }

    #[test]
    fn rejects_oversized_buffer_before_requesting_an_adapter() {
        let count = 1024 * 1024 * 1024 / std::mem::size_of::<f32>() + 1;
        assert!(WgpuRuleLayer::new(count, 1, 0.5, 0.01, 0.005, 20.0, 20.0, 20.0, 1.0).is_none());
    }

    #[test]
    fn rejects_invalid_configuration_before_requesting_an_adapter() {
        assert!(WgpuRuleLayer::new(1, 4, 0.5, 0.01, 0.005, 20.0, 20.0, 20.0, 1.0).is_none());
        assert!(WgpuRuleLayer::new(1, 1, f32::NAN, 0.01, 0.005, 20.0, 20.0, 20.0, 1.0).is_none());
    }

    #[test]
    #[ignore = "requires explicit software Vulkan adapter execution"]
    fn wgpu_eligent_matches_cpu_and_responds_to_reward_sign() {
        software_context();
        let count = 4;
        let mut gpu = WgpuRuleLayer::new(count, 0, 0.5, 0.1, 0.001, 20.0, 20.0, 1.0, 1.0).unwrap();
        let mut cpu: Vec<crate::EligentRule> = (0..count)
            .map(|_| crate::EligentRule {
                threshold: 1.0,
                target_rate: 0.1,
                eta_intrinsic: 0.001,
                eligibility_trace: 0.0,
                tau_e: 1.0,
                weight: 0.5,
                sum_weights: 0.5,
                target_sum_weights: 1.0,
            })
            .collect();

        // Step 1: zero reward with spikes must keep weights at 0.5 on both CPU and GPU.
        let pre = [1.0_f32, 1.0, 1.0, 0.0];
        let post = [0.0_f32, 1.0, 0.0, 1.0];
        let zero_r = [0.0_f32; 4];
        gpu.step(&pre, &post, &zero_r, 1.0);
        for i in 0..count {
            use crate::PlasticityRule;
            cpu[i].step(pre[i] >= 1.0, post[i] >= 1.0, zero_r[i], 1.0);
        }
        let w_gpu_1 = gpu.get_weights().unwrap();
        for i in 0..count {
            assert!(
                (w_gpu_1[i] - 0.5).abs() < 1e-6,
                "GPU ELIGENT weight[{i}] moved under zero reward: {}",
                w_gpu_1[i]
            );
            assert!((w_gpu_1[i] - cpu[i].weight).abs() < 1e-5);
        }

        // Step 2: positive, small positive, negative, and unspiked rewards.
        let rewards = [0.5_f32, 0.1, -0.5, 0.5];
        gpu.step(&pre, &post, &rewards, 1.0);
        for i in 0..count {
            use crate::PlasticityRule;
            cpu[i].step(pre[i] >= 1.0, post[i] >= 1.0, rewards[i], 1.0);
        }
        let w_gpu_2 = gpu.get_weights().unwrap();
        assert!(w_gpu_2[0] > w_gpu_2[1] && w_gpu_2[1] > 0.5 && w_gpu_2[2] < 0.5);
        for i in 0..count {
            assert!(
                (w_gpu_2[i] - cpu[i].weight).abs() < 1e-5,
                "CPU/GPU ELIGENT parity mismatch at {i}: gpu={} cpu={}",
                w_gpu_2[i],
                cpu[i].weight
            );
        }

        // Step 3: hit ceiling then recover below 1.0 under negative reward.
        let boost = [3.0_f32, 0.0, 0.0, 0.0];
        let depress = [-0.5_f32, 0.0, 0.0, 0.0];
        gpu.step(&pre, &post, &boost, 1.0);
        gpu.step(&pre, &post, &depress, 1.0);
        for i in 0..count {
            use crate::PlasticityRule;
            cpu[i].step(pre[i] >= 1.0, post[i] >= 1.0, boost[i], 1.0);
            cpu[i].step(pre[i] >= 1.0, post[i] >= 1.0, depress[i], 1.0);
        }
        let w_gpu_3 = gpu.get_weights().unwrap();
        assert!(w_gpu_3[0] < 0.95);
        for i in 0..count {
            assert!((w_gpu_3[i] - cpu[i].weight).abs() < 1e-5);
        }
    }

    #[test]
    #[ignore = "requires explicit software Vulkan adapter execution"]
    fn wgpu_empty_rewards_do_not_replay_stale_buffer() {
        software_context();
        let count = 8;
        let mut gpu = WgpuRuleLayer::new(count, 2, 0.5, 0.1, 0.05, 20.0, 20.0, 20.0, 1.0).unwrap();
        let ones = vec![1.0_f32; count];
        let zeros = vec![0.0_f32; count];
        let pos_rewards = vec![0.5_f32; count];

        // Build eligibility (pre then post) and apply positive reward on step 2.
        gpu.step(&ones, &zeros, &zeros, 1.0);
        gpu.step(&zeros, &ones, &pos_rewards, 1.0);
        let after_reward = gpu.get_weights().unwrap();
        assert!(after_reward[0] > 0.5);

        // Step 3 passes EMPTY rewards (&[]): stale 0.5 reward buffer must NOT replay.
        gpu.step(&zeros, &zeros, &[], 1.0);
        let after_empty = gpu.get_weights().unwrap();
        assert_eq!(
            after_empty, after_reward,
            "Empty rewards slice replayed stale GPU rewards_buf"
        );
    }
}
