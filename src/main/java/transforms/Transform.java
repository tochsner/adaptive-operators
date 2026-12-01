package transforms;

import beast.base.inference.StateNode;

public sealed interface Transform<T extends StateNode, V> permits IntVectorTransform, RealScalarTransform, RealVectorTransform {

    int getDimension();
    boolean isContinuous();
    V get();
    void set(V value);
    double getLogJacobianCorrection();
    T getStateNode();

}
