using ModelingToolkit, FMI, FMIZoo, OrdinaryDiffEq, SciMLBase
using ModelingToolkit: t_nounits as t, D_nounits as D
import DifferentiationInterface as DI

function rhs(prob, u, time)
    du = similar(u, promote_type(eltype(u), typeof(time)))
    prob.f(du, u, prob.p, time)
    return du
end

@testset "Model Exchange state Jacobian and stiff solve" begin
    fmu = loadFMU("VanDerPol", "ModelicaReferenceFMUs", "0.0.39", "3.0"; type = :ME)
    @mtkcompile sys = ModelingToolkit.FMIComponent(Val(3); fmu, type = :ME)
    indices = Int[findfirst(isequal(v), unknowns(sys)) for v in (sys.x0, sys.x1)]
    for start in (0.0, 1.0e8)
        prob = ODEProblem(sys, [sys.x0 => 1.0, sys.x1 => 2.0], (start, start + 1))
        for backend in (DI.AutoForwardDiff(), DI.AutoForwardDiff(; chunksize = 1))
            jac = DI.jacobian(u -> rhs(prob, u, start), backend, prob.u0)
            @test jac[indices, indices] ≈ [0.0 1.0; -5.0 0.0] atol = 1.0e-7
        end
    end
    prob = ODEProblem(sys, [sys.x0 => 1.0, sys.x1 => 2.0], (0.0, 1.0))
    stiff = solve(prob, Rodas5P(); reltol = 1.0e-8, abstol = 1.0e-10)
    explicit = solve(prob, Tsit5(); reltol = 1.0e-8, abstol = 1.0e-10)
    @test SciMLBase.successful_retcode(stiff)
    @test SciMLBase.successful_retcode(explicit)
    @test stiff.stats.njacs > 0
    @test stiff.u[end] ≈ explicit.u[end] rtol = 1.0e-6
end

@testset "Model Exchange time derivative" begin
    fmu = loadFMU(joinpath(@__DIR__, "fmus", "SimpleArrayModel.fmu"); type = :ME)
    @mtkcompile sys = ModelingToolkit.FMIComponent(Val(2); fmu, type = :ME, fmu_initial_states = true)
    x = getproperty(sys, Symbol("x[1,1]"))
    i = findfirst(isequal(x), unknowns(sys))
    for start in (0.0, 1.0e9)
        prob = ODEProblem(sys, Dict(), (start, start + 1))
        slope = DI.derivative(time -> rhs(prob, prob.u0, time), DI.AutoForwardDiff(), start)
        @test slope[i] ≈ cos(start) atol = 1.0e-7
        @test rhs(prob, prob.u0, start)[i] ≈ -prob.u0[i] + sin(start)
    end
end

@testset "Model Exchange feedthrough and state output" begin
    fmu = loadFMU(joinpath(@__DIR__, "fmus", "SimpleAdder.fmu"); type = :ME)
    @named adder = ModelingToolkit.FMIComponent(Val(2); fmu, type = :ME)
    @variables x(t) = 2.0
    @mtkcompile sys = System(
        [adder.a ~ x, adder.b ~ 3x, D(x) ~ adder.out + adder.out2], t; systems = [adder]
    )
    prob = ODEProblem(sys, [sys.adder.c => 1.0], (0.0, 1.0))
    indices = Int[findfirst(isequal(v), unknowns(sys)) for v in (sys.x, sys.adder.c)]
    jac = DI.jacobian(u -> rhs(prob, u, 0.0), DI.AutoForwardDiff(), prob.u0)
    @test jac[indices, indices] ≈ [4.0 2.0; 4.0 0.0] atol = 1.0e-7
end

@testset "Model Exchange rejects nested seeds before instantiation" begin
    fmu = loadFMU(joinpath(@__DIR__, "fmus", "SimpleAdder.fmu"); type = :ME)
    ext = Base.get_extension(ModelingToolkit, :MTKFMIExt)
    md = fmu.modelDescription
    wrapper = ext.FMI2InstanceWrapper(
        fmu, md.derivativeValueReferences, md.stateValueReferences, md.outputValueReferences,
        md.parameterValueReferences, md.inputValueReferences, 1.0e-6
    )
    backend = DI.AutoForwardDiff()
    input_slope(x) = DI.derivative(
        a -> first(wrapper([x], [a, 0.0], [1.0], 0.0)), backend, 3.0
    )
    @test_throws ArgumentError DI.derivative(input_slope, backend, 1.0)
    @test wrapper.instance === nothing
end

const MEExt = Base.get_extension(ModelingToolkit, :MTKFMIExt)

struct ProbeFMU
    modelDescription::NamedTuple
end

MEExt.fmi_kind(::ProbeFMU, mv) = mv.kind

Base.@kwdef mutable struct MixedPrecisionProbe
    state_value_references::Vector{UInt32} = UInt32[1]
    fmu::ProbeFMU = ProbeFMU((; derivativeValueReferences = UInt32[5], modelVariables = []))
    native_queries::Union{Nothing, Vector{Vector{UInt32}}} = nothing
    input_split::MEExt.InputSplit = MEExt.InputSplit([(:Float64, UInt32(2))], [false])
    outputs::MEExt.TypedValueReferences = MEExt.TypedValueReferences([(:Float32, UInt32(3)), (:Float64, UInt32(4))])
    outputs_buffer::Vector{Float64} = zeros(2)
    next_event_time::Float64 = NaN
    solve_end::Float64 = Inf
    in_solve::Bool = false
    event_indicators::Vector{Float64} = Float64[]
    evaluate::Function = z -> Float64[sin(16z), Float32(1024 + z), sin(8z)]
    instance::Vector{NTuple{3, Float64}} = NTuple{3, Float64}[]
    failure::Union{Nothing, AssertionError} = nothing
end

MEExt.me_provides_partials(w::MixedPrecisionProbe) = !isnothing(w.native_queries)
MEExt.fmi_version(::MixedPrecisionProbe) = Val(3)

function MEExt.me_column(w::MixedPrecisionProbe, refs, known)
    push!(w.native_queries, refs)
    return [ref == 5 ? 1.0 : 2.0 for ref in refs]
end

function (w::MixedPrecisionProbe)(x, u, p, time; trial_from = nothing)
    push!(w.instance, (only(x), only(u), time))
    z = only(x) + only(u) + time
    !isnothing(w.failure) && !iszero(z) && throw(w.failure)
    isempty(w.event_indicators) || (w.event_indicators[1] = time - 1.0e-9)
    if !isnothing(trial_from) && !MEExt.me_same_mode(trial_from, w.event_indicators)
        return nothing
    end
    return w.evaluate(z)
end

@testset "Model Exchange mixed precision and trial lifetime" begin
    backend = DI.AutoForwardDiff()
    sample(w, x, u, t) = MEExt.me_forward(w, [x], [u], Float64[], t)
    probe = MixedPrecisionProbe()
    for f in (
            v -> sample(probe, v, 0.0, 0.0), v -> sample(probe, 0.0, v, 0.0),
            v -> sample(probe, 0.0, 0.0, v),
        )
        @test DI.derivative(f, backend, 0.0) ≈ [16.0, 1.0, 8.0] atol = 1.0e-7
        @test last(probe.instance) == (0.0, 0.0, 0.0)
    end
    boundary = MixedPrecisionProbe(; next_event_time = nextfloat(1.0))
    @test_throws DomainError DI.derivative(t -> sample(boundary, 0.0, 0.0, t), backend, 1.0)
    @test boundary.instance == [(0.0, 0.0, 1.0)]

    failed = MixedPrecisionProbe(; failure = AssertionError("fmi3StatusFatal"))
    @test_throws failed.failure DI.derivative(v -> sample(failed, v, 0.0, 0.0), backend, 0.0)
    @test length(failed.instance) == 2
end

@testset "Model Exchange local derivative probes" begin
    backend = DI.AutoForwardDiff()
    sample(w, x, u, t) = MEExt.me_forward(w, [x], [u], Float64[], t)
    fast = MixedPrecisionProbe(;
        input_split = MEExt.InputSplit([(:Float32, UInt32(2))], [false]),
        evaluate = z -> [sin(1000 * (Float64(Float32(z)) - 1)), 0.0, 0.0]
    )
    slope = DI.derivative(v -> sample(fast, 0.0, v, 0.0), backend, 1.0)
    @test slope ≈ [1000.0, 0.0, 0.0] rtol = 1.0e-7

    for direction in (-1.0, 1.0)
        edge = direction * Float64(prevfloat(Float32(131072)))
        for (pivot, degree) in ((edge, 2), (edge, 3), (direction * 2.0^20, 2))
            asymmetric = MixedPrecisionProbe(;
                input_split = fast.input_split,
                evaluate = z -> begin
                    δ = Float64(Float32(z)) - pivot
                    [δ + δ^degree, 0.0, 0.0]
                end
            )
            @test DI.derivative(v -> first(sample(asymmetric, 0.0, v, 0.0)), backend, pivot) == 1.0
        end

        function guarded(v, _)
            δ = only(v) - direction
            direction * δ < 1.5 * eps(1.0f0) || return nothing
            return [δ + δ^2]
        end
        groups = [(cbrt(eps(Float64)), [1], [eps(0.0)])]
        @test only(MEExt.me_centered_column(guarded, [direction], 1, Float32, groups, [0.0])) == 1.0
    end

    shifted = MixedPrecisionProbe(;
        evaluate = z -> [(z - 1.0e8) / hypot(1.0, z - 1.0e8), 0.0, 0.0]
    )
    shifted_slope = DI.derivative(v -> first(sample(shifted, 0.0, v, 0.0)), backend, 1.0e8)
    @test shifted_slope ≈ 1.0 atol = 1.0e-7

    offset = MixedPrecisionProbe(;
        evaluate = z -> Float64[1.0e12 + z, Float32(1024 + sin(1000z)), 0.0]
    )
    local_slope = DI.derivative(v -> sample(offset, v, 0.0, 0.0), backend, 0.0)
    @test local_slope[1] == 1.0
    # A Float32 increment near 1024 is 2^-13, comparable to the final input step.
    @test local_slope[2] ≈ 1000.0 rtol = 1.0e-3

    coarse = MixedPrecisionProbe(; evaluate = z -> Float64[z, Float32(1.0e8 + z), z])
    @test_throws DomainError DI.derivative(v -> sample(coarse, v, 0.0, 0.0), backend, 0.0)

    outputs = MEExt.TypedValueReferences([(:Float64, UInt32(3)), (:Float64, UInt32(4))])
    crossing = MixedPrecisionProbe(;
        outputs, event_indicators = [0.0], evaluate = z -> [max(0.0, z - 1.0e-9), z, 0.0]
    )
    @test DI.derivative(t -> sample(crossing, 0.0, 0.0, t), backend, 0.0) ≈ [0.0, 1.0, 0.0]
    @test only(crossing.event_indicators) == -1.0e-9

    bounded = MixedPrecisionProbe(; outputs, solve_end = 1.0e-6, evaluate = z -> [z, z, z])
    @test DI.derivative(t -> sample(bounded, 0.0, 0.0, t), backend, 0.0) ≈ ones(3)
    @test all(point -> 0.0 <= point[3] <= bounded.solve_end, bounded.instance)
    backward = MixedPrecisionProbe(; solve_end = 1.0)
    @test_throws r"requires a forward interval" DI.derivative(t -> sample(backward, 0.0, 0.0, t), backend, 2.0)
end

@testset "Model Exchange differentiates only requested rows" begin
    backend = DI.AutoForwardDiff()
    sample(w, x) = MEExt.me_forward(w, [x], [0.0], Float64[], 0.0)
    unused = MixedPrecisionProbe(; evaluate = z -> [z, 1.0e8, 2z])
    @test DI.derivative(v -> first(sample(unused, v)), backend, 0.0) ≈ 1.0
    @test DI.derivative(v -> sample(unused, v)[3], backend, 0.0) ≈ 2.0
    @test_throws DomainError DI.derivative(v -> sample(unused, v)[2], backend, 0.0)

    variables = [
        (; valueReference = UInt32(3), kind = :Float32, variability = FMI.fmi3VariabilityConstant),
        (; valueReference = UInt32(4), kind = :Float64, variability = FMI.fmi3VariabilityContinuous),
    ]
    native = MixedPrecisionProbe(;
        fmu = ProbeFMU((; derivativeValueReferences = UInt32[5], modelVariables = variables)),
        native_queries = Vector{UInt32}[], evaluate = z -> [z, 1.0e8, 2z]
    )
    @test DI.derivative(v -> sample(native, v), backend, 0.0) == [1.0, 0.0, 2.0]
    @test native.native_queries == [UInt32[5], UInt32[4]]
    empty!(native.native_queries)
    live(x) = MEExt.MEOutputs(2)(native, [x], [0.0], Float64[], 0.0, 0, 0, (; active = true))
    @test DI.derivative(x -> live(x)[2], backend, 0.0) == 2.0
    @test native.native_queries == [UInt32[4]]
end

@testset "Model Exchange checks indicators before derivative getters" begin
    backend = DI.AutoForwardDiff()
    guarded = MixedPrecisionProbe(;
        event_indicators = [0.0],
        evaluate = z -> z > 1.0e-9 ? error("Discard beyond event") : [z, 0.0, 0.0]
    )
    f(t) = first(MEExt.me_forward(guarded, [0.0], [0.0], Float64[], t))
    @test DI.derivative(f, backend, 0.0) ≈ 1.0
    @test only(guarded.event_indicators) == -1.0e-9
end

@testset "Native FMI 3 trial across an event" begin
    fmu = loadFMU("BouncingBall", "ModelicaReferenceFMUs", "0.0.39", "3.0"; type = :ME)
    md = fmu.modelDescription
    wrapper = MEExt.FMI3InstanceWrapper(
        fmu, md.derivativeValueReferences, md.stateValueReferences, UInt32[],
        md.parameterValueReferences, UInt32[]
    )
    try
        p = [-9.81, 0.7]
        wrapper([1.0, 0.0], Float64[], p, 0.0)
        trial_from = copy(wrapper.event_indicators)
        before = copy(wrapper.states_buffer)
        trial = wrapper([-1.0, 2.0], Float64[], p, 0.0; trial_from)
        @test isnothing(trial)
        @test wrapper.states_buffer == before
    finally
        MEExt.reset_instance!(wrapper)
    end
end

@testset "Native FMI 2 directional derivatives" begin
    fmu = loadFMU("VanDerPol", "ModelicaReferenceFMUs", "0.0.39", "2.0"; type = :ME)
    md = fmu.modelDescription
    wrapper = MEExt.FMI2InstanceWrapper(
        fmu, md.derivativeValueReferences, md.stateValueReferences, UInt32[],
        md.parameterValueReferences, UInt32[], 1.0e-6
    )
    try
        @test MEExt.me_provides_partials(wrapper)
        f(x) = wrapper(x, Float64[], [1.0], 1.0e8)
        @test DI.jacobian(f, DI.AutoForwardDiff(), [1.0, 2.0])[1:2, :] == [0.0 1.0; -5.0 0.0]
    finally
        MEExt.reset_instance!(wrapper)
    end
end

@testset "Model Exchange AD closes a failed stiff step" begin
    fmu = loadFMU("VanDerPol", "ModelicaReferenceFMUs", "0.0.39", "3.0"; type = :ME)
    ext = Base.get_extension(ModelingToolkit, :MTKFMIExt)
    md = fmu.modelDescription
    wrapper = ext.FMI3InstanceWrapper(
        fmu, md.derivativeValueReferences, md.stateValueReferences, UInt32[],
        md.parameterValueReferences, UInt32[]
    )
    function f!(du, u, p, time)
        values = wrapper(u, Float64[], [1.0], time)
        du[1], du[2] = values[1], values[2]
        return nothing
    end
    prob = ODEProblem(f!, [1.0, 2.0], (1.0, 1.1))
    try
        integrator = init(prob, Rodas5P(); dt = 1.0e-3)
        wrapper([1.0, 2.0], Float64[], [1.0], integrator.t)
        wrapper.in_solve = true
        wrapper.next_event_time = nextfloat(integrator.t)
        @test_throws r"Model Exchange needs two representable trial times" step!(integrator)
        @test isnothing(wrapper.instance)
        @test !wrapper.in_solve
    finally
        ext.reset_instance!(wrapper)
    end
end

@testset "Model Exchange AD closes sibling instances" begin
    first_fmu = loadFMU("Stair", "ModelicaReferenceFMUs", "0.0.39", "2.0"; type = :ME)
    second_fmu = loadFMU("VanDerPol", "ModelicaReferenceFMUs", "0.0.39", "3.0"; type = :ME)
    @named a = ModelingToolkit.FMIComponent(Val(2); fmu = first_fmu, type = :ME)
    @named b = ModelingToolkit.FMIComponent(Val(3); fmu = second_fmu, type = :ME)
    @mtkcompile sys = System(Equation[], t; systems = [a, b])
    prob = ODEProblem(sys, [sys.b.x0 => 1.0, sys.b.x1 => 2.0], (0.25, 0.35))
    integ = init(prob, Rodas5P(); dt = 1.0e-3)
    @test (length(first_fmu.components), length(second_fmu.instances)) == (1, 1)
    first_wrapper = integ.ps[sys.a.wrapper]
    second_wrapper = integ.ps[sys.b.wrapper]
    second_wrapper.next_event_time = nextfloat(integ.t)
    @test_throws r"Model Exchange needs two representable trial times" step!(integ)
    @test !first_wrapper.in_solve && !second_wrapper.in_solve
    @test isempty(first_fmu.components)
    @test isempty(second_fmu.instances)
end
