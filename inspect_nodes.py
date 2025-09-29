import onnx
from pyinfinitensor.onnx import OnnxStub, backend

# 加载ONNX模型
model = onnx.load("resnet18_opset22.onnx")  # 或者其他模型文件

# 创建OnnxStub，转换到InfiniTensor
stub = OnnxStub(model, backend.cpu_runtime())

# 获取所有转换后的算子
operators = stub.handler.operators()

print("转换后的节点列表：")
for i, op in enumerate(operators):
    ty = op.op_type().id()
    print(f"{i}: {ty.name} - 输入: {[inp.shape() for inp in op.inputs()]} - 输出: {[out.shape() for out in op.outputs()]}")

# 将转换后的图导出为ONNX
try:
    converted_model = stub.to_onnx("converted_resnet18_opset22")
    # 设置使用ONNX opset 19
    from onnx import helper
    converted_model.opset_import[0].version = 22
    onnx.save(converted_model, "converted_resnet18_opset22.onnx")
    print("\n转换后的模型已保存为 converted_resnet18_opset22.onnx (opset 22)")
except Exception as e:
    print(f"\n导出ONNX失败: {e}")