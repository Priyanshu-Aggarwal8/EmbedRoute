use crate::GpuContext;

pub struct CompiledKernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl CompiledKernel {
    pub fn new(ctx: &GpuContext, label: &str, shader: wgpu::ShaderModuleDescriptor<'_>) -> Self {
        let module = ctx.device.create_shader_module(shader);
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: ctx.pipeline_cache.as_ref(),
            });
        let layout = pipeline.get_bind_group_layout(0);
        Self { pipeline, layout }
    }

    pub fn bind(
        &self,
        ctx: &GpuContext,
        label: &str,
        bindings: &[&wgpu::Buffer],
    ) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry<'_>> = bindings
            .iter()
            .enumerate()
            .map(|(i, buf)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buf.as_entire_binding(),
            })
            .collect();

        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.layout,
            entries: &entries,
        })
    }

    pub fn encode_bound(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        bind_group: &wgpu::BindGroup,
        workgroups: [u32; 3],
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
    }

    pub fn encode(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        bindings: &[&wgpu::Buffer],
        workgroups: [u32; 3],
    ) {
        let bind_group = self.bind(ctx, label, bindings);
        self.encode_bound(encoder, label, &bind_group, workgroups);
    }
}

pub fn dispatch_compute(
    ctx: &GpuContext,
    label: &str,
    shader: wgpu::ShaderModuleDescriptor<'_>,
    bindings: &[&wgpu::Buffer],
    workgroups: [u32; 3],
) {
    let kernel = CompiledKernel::new(ctx, label, shader);
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    kernel.encode(ctx, &mut encoder, label, bindings, workgroups);
    ctx.queue.submit(Some(encoder.finish()));
}
