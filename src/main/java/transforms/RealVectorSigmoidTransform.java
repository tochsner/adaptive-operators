package transforms;

import beast.base.core.BEASTObject;
import beast.base.core.Input;
import beast.base.spec.domain.UnitInterval;
import beast.base.spec.inference.parameter.RealVectorParam;

public class RealVectorSigmoidTransform extends BEASTObject implements RealVectorTransform<RealVectorParam<? extends UnitInterval>> {

    private static final double ODDS_OFFSET = 1e-6;

    public final Input<? extends RealVectorParam<? extends UnitInterval>> parameterInput = new Input<>("parameter", "");

    private RealVectorParam<? extends UnitInterval> parameter;

    @Override
    public void initAndValidate() {
        this.parameter = this.parameterInput.get();
    }

    @Override
    public Double[] get() {
        Double[] transformed = new Double[this.parameter.size()];
        for (int i = 0; i < this.parameter.size(); i++) {
            double p = this.parameter.get(i);
            transformed[i] = Math.log(this.ODDS_OFFSET + p / (1.0 - p));
        }
        return transformed;
    }

    @Override
    public void set(Double[] value) {
        for (int i = 0; i < this.parameter.size(); i++) {
            double odds = Math.exp(value[i]) - this.ODDS_OFFSET;
            this.parameter.set(i, odds / (1.0 + odds));
        }
    }

    @Override
    public double getLogJacobianCorrection() {
        double logCorrection = 0.0;
        for (int i = 0; i < this.parameter.size(); i++) {
            logCorrection += this.getLogJacobianCorrection(i);
        }
        return logCorrection;
    }

    @Override
    public double getLogJacobianCorrection(int index) {
        double p = this.parameter.get(index);
        return -Math.log(1.0 - p) - Math.log(p + this.ODDS_OFFSET * (1.0 - p));
    }

    @Override
    public boolean isContinuous() {
        return true;
    }

    @Override
    public RealVectorParam<? extends UnitInterval> getStateNode() {
        return this.parameter;
    }

}
