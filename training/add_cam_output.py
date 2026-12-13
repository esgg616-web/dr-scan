"""add_cam_output.py — เพิ่มผลลัพธ์ "cam" (heatmap) ให้ model.onnx ของ EfficientNet

หลักการ (Class Activation Map): ชั้นสุดท้ายของโมเดลคือ
    logits = W · ค่าเฉลี่ย(feature map) + b
จึงคำนวณ "แผนที่" ของแต่ละระยะได้ตรงๆ เป็น cam = W · feature map + b (Conv 1×1 ใช้น้ำหนักชุดเดิม)
ค่าเฉลี่ยของ cam แต่ละระยะเท่ากับ logits พอดี ผลทายของโมเดลไม่เปลี่ยนเลย

วิธีใช้:
    python add_cam_output.py model.onnx                 (เขียนทับไฟล์เดิม)
    python add_cam_output.py model.onnx model_cam.onnx  (เขียนไฟล์ใหม่)
ต้องมี: pip install onnx onnxruntime numpy
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def add_cam(model):
    g = model.graph
    if any(o.name == "cam" for o in g.output):
        print("โมเดลนี้มี cam อยู่แล้ว")
        return model
    inits = {i.name: i for i in g.initializer}
    consumers = {}
    for n in g.node:
        for x in n.input:
            consumers.setdefault(x, []).append(n)

    def head_after(pool):
        """เดินจาก pooling ผ่าน Flatten/Reshape/Squeeze ไปหา Gemm หรือ MatMul ที่น้ำหนักเป็นค่าคงที่"""
        cur = pool.output[0]
        for _ in range(4):
            nxt = consumers.get(cur, [])
            if len(nxt) != 1:
                return None
            n = nxt[0]
            if n.op_type in ("Flatten", "Reshape", "Squeeze"):
                cur = n.output[0]
                continue
            if n.op_type in ("Gemm", "MatMul") and len(n.input) > 1 and n.input[1] in inits:
                return n
            return None
        return None

    # EfficientNet มี GlobalAveragePool หลายจุด (ในบล็อก squeeze-excitation) เลือกจุดที่ต่อกับชั้น classifier
    found = [(p, head_after(p)) for p in g.node if p.op_type in ("GlobalAveragePool", "ReduceMean")]
    found = [(p, n) for p, n in found if n is not None]
    if len(found) != 1:
        raise SystemExit(f"หา pooling ก่อนชั้น classifier ได้ {len(found)} จุด (ต้องเป็น 1)")
    pool, n = found[0]
    feat = pool.input[0]

    if n.op_type == "Gemm":
        att = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        W = numpy_helper.to_array(inits[n.input[1]]).astype(np.float32)
        if not att.get("transB", 0):
            W = W.T
        W = W * float(att.get("alpha", 1.0))
        b = numpy_helper.to_array(inits[n.input[2]]).astype(np.float32) * float(att.get("beta", 1.0)) \
            if len(n.input) > 2 else np.zeros(W.shape[0], np.float32)
    elif n.op_type == "MatMul":
        W = numpy_helper.to_array(inits[n.input[1]]).astype(np.float32).T
        add = consumers.get(n.output[0], [])
        b = np.zeros(W.shape[0], np.float32)
        if len(add) == 1 and add[0].op_type == "Add":
            other = [x for x in add[0].input if x != n.output[0]][0]
            b = numpy_helper.to_array(inits[other]).astype(np.float32).reshape(-1)
    else:
        raise SystemExit(f"ไม่รู้จักชั้น classifier แบบ {n.op_type}")

    k, c = W.shape
    print(f"feature map: {feat}  classifier: {k} คลาส × {c} ช่อง")
    g.initializer.append(numpy_helper.from_array(W.reshape(k, c, 1, 1), "cam_weight"))
    g.initializer.append(numpy_helper.from_array(b, "cam_bias"))
    g.node.append(helper.make_node("Conv", [feat, "cam_weight", "cam_bias"], ["cam"], kernel_shape=[1, 1], name="CAM"))
    g.output.append(helper.make_tensor_value_info("cam", TensorProto.FLOAT, ["N", k, "H", "W"]))
    return model


def verify(path_cam):
    import onnxruntime as ort
    s = ort.InferenceSession(path_cam, providers=["CPUExecutionProvider"])
    shape = [d if isinstance(d, int) else 1 for d in s.get_inputs()[0].shape]
    x = np.random.RandomState(0).randn(*shape).astype(np.float32)
    outs = dict(zip([o.name for o in s.get_outputs()], s.run(None, {s.get_inputs()[0].name: x})))
    logits = outs[[k for k in outs if k != "cam"][0]]
    cam = outs["cam"]
    diff = float(np.abs(cam.mean(axis=(2, 3)) - logits).max())
    print(f"cam: {cam.shape}  ค่าเฉลี่ยของ cam เทียบ logits ต่างกันสูงสุด {diff:.2e} (ควรใกล้ 0)")
    if diff > 1e-3:
        raise SystemExit("cam ไม่ตรงกับ logits")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else src
    m = add_cam(onnx.load(src))
    onnx.checker.check_model(m)
    onnx.save_model(m, dst, save_as_external_data=False)
    verify(dst)
    print(f"บันทึก {dst} แล้ว")
