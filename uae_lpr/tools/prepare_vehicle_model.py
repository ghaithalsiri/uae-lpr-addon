"""Build-time step: make the vehicle model used for body type and appearance.

Takes MobileNetV2 (ONNX Model Zoo, Apache-2.0, ImageNet) and adds its pooled
1280-number features as a second output, so one run gives both the ImageNet
classes (for the body type) and an appearance fingerprint of the car.

    python prepare_vehicle_model.py mobilenetv2-12.onnx vehicle.onnx
"""

import sys

import onnx
from onnx import TensorProto, helper

FEATURES = "472"  # input of the final Gemm (classifier): the pooled features


def main(src: str, dst: str) -> None:
    m = onnx.load(src)
    last = m.graph.node[-1]
    if last.op_type != "Gemm" or last.input[0] != FEATURES:
        raise SystemExit(f"unexpected model layout: {last.op_type} {list(last.input)}")
    m.graph.output.append(helper.make_tensor_value_info(FEATURES, TensorProto.FLOAT, ["batch", 1280]))
    m.graph.output[-1].name = FEATURES
    onnx.checker.check_model(m)
    onnx.save(m, dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
