# ADR-0002: Precision and WGSL portability (`f32` golden baseline)

- **Status:** Accepted
- **Date:** 2026-12-11

## Context

WebGPU / `wgpu` supports optional `f16` shader arithmetic via `wgpu::Features::SHADER_F16`, but software Vulkan adapters used in free CI (Mesa Lavapipe) and older drivers vary in `SHADER_F16` support. Additionally, raw `f16` accumulation across 384-element dot products can exceed the `1e-4` differential test tolerance against CPU `f32` references.

## Decision

Standardize v1 storage and compute buffers on IEEE-754 `f32` using core WebGPU WGSL features only (`required_features: wgpu::Features::empty()`). Validate every `.wgsl` shader with `naga` against SPIR-V, MSL, and HLSL targets in tests and CI.

In Phase 2, reduced-bandwidth weight storage will use WGSL built-in `pack2x16float` / `unpack2x16float` inside standard `u32` storage arrays with `f32` accumulation, preserving zero extra adapter feature requirements.

## Consequences

- Every test suite runs identically on NVIDIA, AMD, Apple Metal, Windows DX12, and Linux Mesa Lavapipe Vulkan.
- CPU golden tests and GPU shaders share the exact `1e-4` `f32` differential bound without precision exemptions.
