module MTKOrdinaryDiffEqCoreExt

import ModelingToolkitBase
import OrdinaryDiffEqCore

ModelingToolkitBase.records_state_saves(::OrdinaryDiffEqCore.ODEIntegrator) = true

function OrdinaryDiffEqCore.save_discrete_state!(::ModelingToolkitBase.AbstractSystem, integ, i, finalizing)
    return ModelingToolkitBase.save_boundary_state!(integ, i, finalizing)
end

end
