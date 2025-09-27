# clone yolov5 repo before run this script
# Edit model_path to your onnx model path
from yolov5.utils.general import non_max_suppression, scale_boxes
model_path = 'yolov5s.onnx'

import onnx
import torch
import numpy as np
from pyinfinitensor.onnx import OnnxStub, backend
import cv2
import requests
from PIL import Image
from onnxruntime import InferenceSession
from onnx import ValueInfoProto

# Load class names (COCO)
names = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
         'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
         'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
         'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
         'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
         'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
         'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
         'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
         'hair drier', 'toothbrush']

def infer_with_all_outputs(model: onnx.ModelProto, input_data) -> dict:
    """
    Run inference with ONNX Runtime and collect all intermediate outputs.
    """
    # Collect all node outputs as potential intermediate outputs
    collection = set()
    for node in model.graph.node:
        for output in node.output:
            collection.add(output)
    # Add them to model outputs
    model.graph.output.extend([ValueInfoProto(name=x) for x in collection])
    
    session = InferenceSession(model.SerializeToString())
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_data})
    output_names = [x.name for x in session.get_outputs()]
    return dict(zip(output_names, [x.flatten() for x in outputs]))

def calculate_mse(output1, output2):
    """
    Calculate Mean Squared Error between two flattened outputs.
    """
    return np.sum((output1 - output2) ** 2) / len(output1)

if __name__ == '__main__':
    onnx_model = onnx.load(model_path)
    model_inf = OnnxStub(onnx_model, backend.cuda_runtime())

    # Load image (zidane)
    im_url = "https://ultralytics.com/images/zidane.jpg"
    im = Image.open(requests.get(im_url, stream=True).raw)
    im = np.array(im)
    im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)

    # Preprocess
    img_size = (640, 640)
    im_resized = cv2.resize(im, img_size)
    im_tensor = torch.from_numpy(im_resized).float() / 255.0
    im_tensor = im_tensor.permute(2, 0, 1).unsqueeze(0)
    images = im_tensor.numpy().astype(np.float32)

    # Inference with ONNX Runtime (for precision verification)
    print("Running inference with ONNX Runtime...")
    output_ort_dict = infer_with_all_outputs(onnx_model, images)
    pred_ort = torch.tensor(output_ort_dict[onnx_model.graph.output[0].name].reshape(1, -1, 85))  # Assuming output shape

    # Inference with InfiniTensor
    print("Running inference with InfiniTensor...")
    next(iter(model_inf.inputs.values())).copyin_numpy(images)
    model_inf.run()
    pred_inf = next(iter(model_inf.outputs.values())).copyout_numpy()
    pred_inf = torch.tensor(pred_inf)

    # Precision verification: Compare final outputs
    mse_final = calculate_mse(pred_ort.flatten(), pred_inf.flatten())
    print(f"Final output MSE: {mse_final}")

    # For intermediate outputs, compare matching names (assuming names are the same)
    print("Comparing intermediate outputs:")
    for name, output_ort in output_ort_dict.items():
        if name in model_inf.outputs:  # InfiniTensor may not expose intermediates, so only final
            output_inf = model_inf.outputs[name].copyout_numpy().flatten()
            mse = calculate_mse(output_ort, output_inf)
            print(f"MSE for {name}: {mse}")
        else:
            print(f"Intermediate {name} not available in InfiniTensor")

    # NMS (using InfiniTensor output for consistency)
    pred = non_max_suppression(pred_inf, 0.25, 0.45, max_det=1000)

    # Output results
    if len(pred[0]):
        det = pred[0]
        det[:, :4] = scale_boxes(img_size, det[:, :4], im.shape).round()
        for *xyxy, conf, cls in det:
            print(f"{xyxy[0]:.2f} {xyxy[1]:.2f} {xyxy[2]:.2f} {xyxy[3]:.2f} {conf:.2f} {int(cls)} {names[int(cls)]}")