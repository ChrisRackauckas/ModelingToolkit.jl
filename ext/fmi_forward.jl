me_wrapped(x) = SciMLBase.value(typeof(x)) !== typeof(x)
me_wrapped_values(v) = isconcretetype(eltype(v)) ?
    SciMLBase.value(eltype(v)) !== eltype(v) : any(me_wrapped, v)

function me_forward_required(states, inputs, params, t)
    return me_wrapped(t) || me_wrapped_values(states) || me_wrapped_values(inputs) ||
        me_wrapped_values(params)
end

me_scalar_type(v) = isconcretetype(eltype(v)) ? eltype(v) :
    mapreduce(typeof, promote_type, v; init = Float64)

function me_forward_type(states, inputs, params, t)
    T = promote_type(Float64, typeof(t), me_scalar_type(states), me_scalar_type(inputs), me_scalar_type(params))
    V = SciMLBase.value(T)
    SciMLBase.value(V) === V ||
        throw(ArgumentError("Model Exchange supports only first-order differentiation."))
    return T
end

# The importer's capability query can use Co-Simulation metadata for a multi-interface FMU.
me_provides_partials(wrapper::FMI2InstanceWrapper) =
    wrapper.fmu.modelDescription.modelExchange.providesDirectionalDerivative === true &&
    FMI.providesDirectionalDerivatives(wrapper.fmu)
me_provides_partials(wrapper::FMI3InstanceWrapper) =
    wrapper.fmu.modelDescription.modelExchange.providesDirectionalDerivatives === true &&
    FMI.providesDirectionalDerivatives(wrapper.fmu)

function me_output_reference(wrapper, index)
    for (kind, positions, refs) in wrapper.outputs.groups
        j = findfirst(==(index), positions)
        if !isnothing(j)
            ref = refs[j]
            continuous = fmi_version(wrapper) isa Val{2} ?
                FMI.fmi2VariabilityContinuous : FMI.fmi3VariabilityContinuous
            for variable in wrapper.fmu.modelDescription.modelVariables
                variable.valueReference == ref && fmi_kind(wrapper.fmu, variable) === kind || continue
                variable.variability in (nothing, continuous) || return nothing
                break
            end
            return ref
        end
    end
    throw(BoundsError(wrapper.outputs_buffer, index))
end

function me_column(wrapper::FMI2InstanceWrapper, refs, known)
    column = Vector{Float64}(undef, length(refs))
    @statuscheck FMI.fmi2GetDirectionalDerivative!(wrapper.instance, refs, [known], [1.0], column)
    return column
end

function me_column(wrapper::FMI3InstanceWrapper, refs, known)
    column = Vector{Float64}(undef, length(refs))
    @statuscheck FMI.fmi3GetDirectionalDerivative!(wrapper.instance, refs, [known], [1.0], column)
    return column
end

# Aim for at least 64 increments of the output at unit slope. Group rows so
# a large offset or low precision on one output does not coarsen every estimate.
function me_probe_groups(wrapper, base, selected)
    spacing = eps.(base)
    ns = length(wrapper.state_value_references)
    for (kind, positions, _) in wrapper.outputs.groups
        kind === :Float32 || continue
        for i in positions
            ns + i in selected || continue
            row = ns + i - first(selected) + 1
            spacing[row] = eps(Float32(base[row]))
        end
    end
    all(isfinite, spacing) || throw(DomainError(base, "Nonfinite Model Exchange output."))
    steps = max.(cbrt(eps(Float64)), 64 .* spacing)
    return map(unique(steps)) do step
        rows = findall(==(step), steps)
        (step, rows, spacing[rows])
    end
end

# Retain a resolved row when another row needs a finer sampling interval.
function me_extrapolate!(estimate, near, far, ratio, width, spacing)
    for i in eachindex(near)
        isfinite(estimate[i]) && continue
        scale = max(1.0, abs(near[i]))
        if 16 * spacing[i] > width * scale
            if iszero(near[i]) && iszero(far[i]) && spacing[i] <= eps(Float32)
                estimate[i] = 0.0
                continue
            end
            throw(DomainError(spacing[i], "Insufficient output resolution for a local Model Exchange slope."))
        end
        correction = (near[i] - far[i]) / (ratio - 1)
        if abs(correction) <= sqrt(cbrt(eps(Float64))) * scale + 2 * spacing[i] / width
            estimate[i] = near[i] + correction
        end
    end
    return all(isfinite, estimate)
end

function me_centered_column(sample, values, i, precision, groups, base)
    v = precision(values[i])
    plus, minus = copy(values), copy(values)
    column = similar(base)
    for (step, rows, spacing) in groups
        # An offset changes representable spacing but need not change the local variation.
        target = min(1 / 16, max(step, eps(v)))
        h = 2 * exp2(ceil(log2(target)))
        previous, previous_product = nothing, Inf
        estimate = fill(NaN, length(rows))
        for _ in 1:64
            plus[i], minus[i] = precision(v + h), precision(v - h)
            # At a power of two, halving can round one endpoint to the center
            # while the nearest neighbors still give a smaller stencil.
            if !isnothing(previous) && (plus[i] == v || minus[i] == v)
                plus[i], minus[i] = nextfloat(v), prevfloat(v)
            end
            a, b = v - minus[i], plus[i] - v
            product = a * b
            a > 0 && b > 0 && product < previous_product || break
            right = sample(plus, rows)
            left = isnothing(right) ? nothing : sample(minus, rows)
            if !isnothing(left)
                # The three-point formula has leading error proportional to a*b,
                # even when Float32 rounding makes the two offsets unequal.
                slope = if a == b
                    (right - left) / (a + b)
                else
                    center = base[rows]
                    ((a / b) * (right - center) + (b / a) * (center - left)) / (a + b)
                end
                if !isnothing(previous)
                    me_extrapolate!(estimate, slope, previous, previous_product / product, min(a, b), spacing) && break
                end
                previous, previous_product = slope, product
            else
                fill!(estimate, NaN)
                previous = nothing
            end
            h /= 2
        end
        all(isfinite, estimate) || throw(DomainError(v, "Cannot resolve a local Model Exchange derivative within this mode."))
        column[rows] = estimate
    end
    return column
end

# Trial times must stay on the current side of the last accepted step.
function me_time_column(sample, time, base, stop, step, spacing)
    stop < time && throw(DomainError(time, "Model Exchange time differentiation requires a forward interval."))
    h = max(min(step, 1 / 16), eps(time))
    far = min(time + 2h, stop)
    isfinite(far) && time < time + (far - time) / 2 < far ||
        throw(DomainError(time, "Model Exchange needs two representable trial times before the solve end and next event."))
    previous = nothing
    width = Inf
    estimate = fill(NaN, length(base))
    for _ in 1:64
        time < far || break
        value = sample(far)
        if !isnothing(value)
            slope = (value - base) / (far - time)
            if !isnothing(previous)
                me_extrapolate!(estimate, slope, previous, width / (far - time), far - time, spacing) && return estimate
            end
            previous, width = slope, far - time
        else
            fill!(estimate, NaN)
            previous = nothing
        end
        near = time + (far - time) / 2
        near < far || break
        far = near
    end
    throw(DomainError(time, "Cannot resolve the Model Exchange time derivative within this mode."))
end

function me_same_mode(indicators, trial_values)
    for (start, trial) in zip(indicators, trial_values)
        isfinite(trial) || return false
        !iszero(start) && (iszero(trial) || signbit(start) != signbit(trial)) && return false
    end
    return true
end

# Generated expressions index an array of outputs. Each indexed output needs its
# own derivative, while a state-only expression needs none of those derivatives.
struct MEForwardValues{T, F} <: AbstractVector{T}
    count::Int
    evaluate::F
end

Base.size(values::MEForwardValues) = (values.count,)
function Base.getindex(values::MEForwardValues, i::Int)
    checkbounds(values, i)
    return values.evaluate(i)
end

function me_forward(wrapper, states, inputs, params, t; outputs_only = false)
    ns, no = length(states), length(wrapper.outputs_buffer)
    function evaluate(selected)
        try
            return me_forward_at(wrapper, states, inputs, params, t, selected)
        catch err
            if wrapper.in_solve && !isnothing(wrapper.instance)
                cleanup_failed_instance!(wrapper, err; terminate = false)
            end
            rethrow()
        end
    end
    result = evaluate(outputs_only ? (1:0) : (1:ns))
    iszero(no) && return result
    function at(i)
        row = outputs_only ? ns + i : i
        ns < row <= ns + no || return result[row]
        return evaluate(row:row)[row]
    end
    return MEForwardValues{eltype(result), typeof(at)}(outputs_only ? no : length(result), at)
end

function me_forward_at(wrapper, states, inputs, params, t, selected)
    T = me_forward_type(states, inputs, params, t)
    x = Float64[SciMLBase.value(v) for v in states]
    u = Float64[SciMLBase.value(v) for v in inputs]
    p = Float64[SciMLBase.value(v) for v in params]
    time = Float64(SciMLBase.value(t))
    any(v -> !isequal(v, SciMLBase.value(v)), params) &&
        throw(ArgumentError("Cannot differentiate an instantiated Model Exchange FMU with respect to its parameters."))
    result = Vector{T}(wrapper(x, u, p, time))
    isempty(selected) && return result
    y = view(result, selected)
    refs = if first(selected) > length(states)
        ref = me_output_reference(wrapper, first(selected) - length(states))
        isnothing(ref) && return result
        me_provides_partials(wrapper) ? [ref] : nothing
    elseif me_provides_partials(wrapper)
        wrapper.fmu.modelDescription.derivativeValueReferences
    end
    dt = t - SciMLBase.value(t)
    base = map(SciMLBase.value, y)
    groups = isnothing(refs) || !iszero(dt) ? me_probe_groups(wrapper, base, selected) : ()
    indicators = copy(wrapper.event_indicators)
    restore = Ref(false)
    function sample(x, u, t, rows)
        restore[] = false
        values = wrapper(x, u, p, t; trial_from = indicators)
        restore[] = true
        return isnothing(values) ? nothing : values[selected[rows]]
    end
    try
        # The residual has zero primal value and carries the caller's full seed.
        for (i, ref) in enumerate(wrapper.state_value_references)
            dx = states[i] - SciMLBase.value(states[i])
            iszero(dx) && continue
            column = isnothing(refs) ?
                me_centered_column((v, rows) -> sample(v, u, time, rows), x, i, Float64, groups, base) :
                me_column(wrapper, refs, ref)
            y .+= dx .* column
        end
        split = wrapper.input_split
        for (kind, positions, vrs) in split.continuous.groups
            for (j, ref) in zip(positions, vrs)
                i = split.continuous_positions[j]
                du = inputs[i] - SciMLBase.value(inputs[i])
                iszero(du) && continue
                precision = kind === :Float32 ? Float32 : Float64
                column = isnothing(refs) ?
                    me_centered_column((v, rows) -> sample(x, v, time, rows), u, i, precision, groups, base) :
                    me_column(wrapper, refs, ref)
                y .+= du .* column
            end
        end
        if !iszero(dt)
            stop = wrapper.solve_end
            if wrapper.next_event_time > time
                stop = min(stop, prevfloat(wrapper.next_event_time))
            end
            for (step, rows, spacing) in groups
                column = me_time_column(
                    τ -> sample(x, u, τ, rows), time, base[rows], stop, step, spacing
                )
                y[rows] .+= dt .* column
            end
        end
    finally
        if restore[] && wrapper.instance !== nothing
            wrapper(x, u, p, time)
        end
    end
    return result
end
