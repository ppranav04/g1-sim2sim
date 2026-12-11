Date: 2026-12-11

## Checkpoint ID:
000202342400

## Versions:
|module|version|
|--------|--------|
|brax|0.14.2|
|jax|0.9.2|
|jaxlib|0.9.2|
|onnx|1.23.2|
|onnxruntime|1.32.0|

## Environment:
 ONNX Runtime used CPUExecutionProvider, and JAX ran on CPU (JAX_PLATFORMS=cpu)

## Input:
1000 obs ~ N(mean, std), seed 42, float32


## What was compared:
The ONNX model loaded from artifacts/policy.onnx on disk (opset 17) vs the Brax deterministic inference function vs the numpy reference forward

| Comparison | max abs diff| Pass/Fail (< 1e-4) |
|--------|--------|--------|
|ONNX vs brax|1.296401e-06|Pass|
|ONNX vs numpy|1.0430813e-06|Pass|
|brax vs numpy|1.2814999e-06|Pass|

*Why it is not 0:*
Each backend sums ~100k float32 products in a different order, so rounding differences of ~1e-7 accumulate to ~1e-6

## Reproduce command:
```
JAX_PLATFORMS=cpu uv run --group train --group export python export/onnx_reference.py <policy_directory> <output_file_path>
```
