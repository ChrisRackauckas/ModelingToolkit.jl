module MTKSundialsExt

import ModelingToolkitBase
import SciMLBase
import Sundials

ModelingToolkitBase.records_state_saves(::SciMLBase.AbstractODEIntegrator{<:Sundials.SundialsODEAlgorithm}) = true

function Sundials.save_discrete_state!(::ModelingToolkitBase.AbstractSystem, integ, i, finalizing)
    return ModelingToolkitBase.save_boundary_state!(integ, i, finalizing)
end

end
