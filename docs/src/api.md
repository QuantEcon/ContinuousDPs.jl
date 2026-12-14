# API Reference

```@meta
CurrentModule = ContinuousDPs
```

## Exported

### Model Construction

```@docs
ContinuousDP
ContinuousDP(::Any, ::Any, ::Real, ::AbstractVecOrMat, ::Any,
             ::ActionSpace)
ContinuousDP(::ContinuousDP)
```

### Action Spaces

```@docs
ActionSpace
ContinuousActions
DiscreteActions
ActionInterval
```

### Solving the Model

```@docs
CollocationSolver
LQASolver
solve
VFI
PFI
LQA
```

### Evaluation and Simulation

```@docs
set_eval_nodes!
simulate
simulate!
```

### LQ Approximation

```@docs
approx_lq
```

### Inserting Breakpoints (Kinked Value Functions)

```@docs
insert_breaks
```

## Internal

```@autodocs
Modules = [ContinuousDPs]
Pages   = [
    "cdp.jl",
    "transition_kernel.jl",
    "inner_solvers.jl",
    "policy_system.jl",
    "lq_approx.jl",
]
Public = false
Order   = [:type, :function]
```
