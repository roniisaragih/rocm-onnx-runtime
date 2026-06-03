#!/usr/bin/env python3
"""ONNX Runtime with ROCm execution provider."""
import onnxruntime as ort
import numpy as np
import time

def get_providers():
    available = ort.get_available_providers()
    print(f"Available providers: {available}")
    if "ROCMExecutionProvider" in available:
        return ["ROCMExecutionProvider", "CPUExecutionProvider"]
    elif "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]

def run_inference(model_path, input_data=None):
    providers = get_providers()
    print(f"Using: {providers}")
    sess = ort.InferenceSession(model_path, providers=providers)
    
    if input_data is None:
        input_shape = sess.get_inputs()[0].shape
        input_data = {sess.get_inputs()[0].name: np.random.randn(*[s if isinstance(s, int) else 1 for s in input_shape]).astype(np.float32)}
    
    start = time.time()
    for _ in range(100):
        outputs = sess.run(None, input_data)
    elapsed = time.time() - start
    print(f"100 iterations: {elapsed:.2f}s ({elapsed/100*1000:.2f}ms/iter)")
    return outputs

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        run_inference(sys.argv[1])
    else:
        print("Usage: python onnx_amd.py <model.onnx>")
