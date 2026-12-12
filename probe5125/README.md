# ModelingToolkitBase initialization gradient trials

This temporary diagnostic branch reproduces the package versions in [downgrade job 150252851894](https://github.com/SciML/ModelingToolkit.jl/actions/runs/48861345472/job/150252851894). The job runs four independent Julia processes. Each rebuilds both chain sizes 50 times and checks every assertion of the original testset. Each OBS line gives the trial number, use_scc flag, ForwardDiff gradient, centered finite difference and initialization problem type.

To run all 200 trials in one process with Julia 1.10.14 from this directory, use

```sh
git clone https://github.com/SciML/ModelingToolkit.jl MTK
git -C MTK checkout a874c9604e6d7a5feb800c4f8a262ea8686bcff3
export GROUP=Initialization JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_PKG_PRECOMPILE_AUTO=0
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. --check-bounds=yes --compiled-modules=no --depwarn=yes repeat.jl 200
```

Check for 200 OBS lines per flag and count FAIL lines. Setup errors and incomplete batches are not passes.
