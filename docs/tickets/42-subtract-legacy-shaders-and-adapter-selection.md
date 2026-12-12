# Ticket 42: Subtract Legacy Shaders & Add EMBEDROUTE_ADAPTER GPU Selection

Status: done

## Goal
Remove genuinely dead pre-varlen WGSL shaders without breaking kernel tests, validate remaining shaders via `naga`, and add deterministic `EMBEDROUTE_ADAPTER` GPU adapter pinning by index or substring in `GpuContext`.
