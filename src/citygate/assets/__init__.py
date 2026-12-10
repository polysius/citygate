"""Turbine health, inspection-driven derates and the capacity model that feeds the supply plan.

Ported from sensor-edge-ai: the C-MAPSS pipeline (operating-condition normalisation, windows,
window features, gradient boosting and linear baselines, isolation forest, fault injection,
RUL metrics). The LSTM/CNN models, autoencoder, Gaussian-process failure forecast, ONNX/INT8
export and Kafka streaming were left out: they never beat gradient boosting there or serve the
edge deployment, not this twin.
"""
