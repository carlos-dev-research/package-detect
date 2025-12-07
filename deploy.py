import gradio as gr
import cv2
import numpy as np
from PIL import Image
from rfdetr import RFDETRBase

# Load model
Wa = "./output/checkpoint_best_total.pth"
model = RFDETRBase(pretrain_weights=Wa)
model.optimize_for_inference(compile=False)

def plot_detections(image, detections):
    img = np.array(image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    for box, score, cid in zip(detections.xyxy,
                               detections.confidence,
                               detections.class_id):
        x1, y1, x2, y2 = map(int,box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color=(0, 0, 255), thickness=2)
        cv2.putText(img,
                    f"{float(score):.2f}",
                    (x1, max(y1-5, 0)),  # prevent text from going above image
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    1,
                    cv2.LINE_AA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    return img

def predict(image):
    detections = model.predict(image)
    y = plot_detections(image,detections)
    return y

app = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil",height=500),
    outputs=gr.Image(type="pil",height=500),
    title="RF-DETR Package Detection")

app.launch()