package transforms;

import beast.base.core.BEASTObject;
import beast.base.core.Input;
import beast.base.spec.domain.NonNegativeReal;
import beast.base.spec.domain.Real;
import beast.base.spec.inference.parameter.RealScalarParam;

public class RealScalarLogTransform extends BEASTObject implements RealScalarTransform<RealScalarParam<? extends Real>> {

    public final Input<? extends RealScalarParam<? extends NonNegativeReal>> parameterInput = new Input<>("parameter", "");

    private RealScalarParam<? extends NonNegativeReal> parameter;

    @Override
    public void initAndValidate() {
        this.parameter = this.parameterInput.get();
    }

    @Override
    public Double get() {
        return Math.log(this.parameter.get() - this.parameter.getLower());
    }

    @Override
    public void set(Double value) {
        if (!Double.isFinite(Math.exp(value) + this.parameter.getLower())) throw new RuntimeException("NaN detection");
        this.parameter.set(Math.exp(value) + this.parameter.getLower());
    }

    @Override
    public double getLogJacobianCorrection() {
        return -this.get();
    }

    @Override
    public boolean isContinuous() {
        return true;
    }

    @Override
    public RealScalarParam<? extends Real> getStateNode() {
        return this.parameter;
    }

}
