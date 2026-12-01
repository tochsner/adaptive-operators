package transforms;

import beast.base.core.BEASTObject;
import beast.base.core.Input;
import beast.base.spec.domain.UnitInterval;
import beast.base.spec.inference.parameter.RealScalarParam;

public class RealScalarSigmoidTransform extends BEASTObject implements RealScalarTransform<RealScalarParam<? extends UnitInterval>> {

    private static final double ODDS_OFFSET = 1e-6;

    public final Input<? extends RealScalarParam<? extends UnitInterval>> parameterInput = new Input<>("parameter", "");

    private RealScalarParam<? extends UnitInterval> parameter;

    @Override
    public void initAndValidate() {
        this.parameter = this.parameterInput.get();
    }

    @Override
    public Double get() {
        double p = this.parameter.get();
        return Math.log(this.ODDS_OFFSET + p / (1.0 - p));
    }

    @Override
    public void set(Double value) {
        double odds = Math.exp(value) - this.ODDS_OFFSET;
        this.parameter.set(odds / (1.0 + odds));
    }

    @Override
    public double getLogJacobianCorrection() {
        double p = this.parameter.get();
        return -Math.log(1.0 - p) - Math.log(p + this.ODDS_OFFSET * (1.0 - p));
    }

    @Override
    public boolean isContinuous() {
        return true;
    }

    @Override
    public RealScalarParam<? extends UnitInterval> getStateNode() {
        return this.parameter;
    }

}
