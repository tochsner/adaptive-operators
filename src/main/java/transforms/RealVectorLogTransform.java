package transforms;

import beast.base.core.BEASTObject;
import beast.base.core.Input;
import beast.base.spec.domain.NonNegativeReal;
import beast.base.spec.domain.Real;
import beast.base.spec.inference.parameter.RealVectorParam;

public class RealVectorLogTransform extends BEASTObject implements RealVectorTransform<RealVectorParam<? extends Real>> {

    public final Input<? extends RealVectorParam<? extends NonNegativeReal>> parameterInput = new Input<>("parameter", "");

    private RealVectorParam<? extends NonNegativeReal> parameter;

    @Override
    public void initAndValidate() {
        this.parameter = this.parameterInput.get();
    }


    @Override
    public Double[] get() {
        Double[] transformed = new Double[this.parameter.size()];
        for (int i = 0; i < this.parameter.size(); i++) {
            transformed[i] = Math.log(this.parameter.get(i) - this.parameter.getLower());
        }
        return transformed;
    }

    @Override
    public void set(Double[] value) {
        for (int i = 0; i < this.parameter.size(); i++) {
            double element = Math.exp(value[i]) + this.parameter.getLower();
            if (!Double.isFinite(element)) throw new RuntimeException("NaN detection");
            this.parameter.set(i, element);
        }
    }

    @Override
    public double getLogJacobianCorrection() {
        double logCorrection = 0.0;

        for (int i = 0; i < this.parameter.size(); i++) {
            logCorrection -= Math.log(this.parameter.get(i) - this.parameter.getLower());
        }

        return logCorrection;
    }

    @Override
    public double getLogJacobianCorrection(int index) {
        return -Math.log(this.parameter.get(index) - this.parameter.getLower());
    }

    @Override
    public boolean isContinuous() {
        return true;
    }

    @Override
    public RealVectorParam<? extends Real> getStateNode() {
        return this.parameter;
    }

}
