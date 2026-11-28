import argparse
from pathlib import Path

import gradio as gr
from PIL import ImageDraw

from package_detect.inference import load_model

parser = argparse.ArgumentParser(description="Serve a fine-tuned RF-DETR Nano package detector with Gradio.")
parser.add_argument(
    "--weight",
    type=Path,
    required=True,
    help="RF-DETR Nano checkpoint to serve, e.g. weight/<run-name>/checkpoint_best_total.pth",
)
args = parser.parse_args()
if not args.weight.is_file():
    parser.error(f"--weight {args.weight} does not exist")

# Load model; see package_detect.inference.load_model.
model = load_model(args.weight)

def plot_detections(image, detections):
    img = image.convert("RGB")
    draw = ImageDraw.Draw(img)

    for box, score in zip(detections.xyxy, detections.confidence):
        x1, y1, x2, y2 = map(int, box)
        draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=2)
        draw.text(
            (x1, max(y1 - 14, 0)),  # prevent text from going above image
            f"{float(score):.2f}",
            fill=(0, 255, 255),
        )
    return img

def predict(image):
    detections = model.predict(image)
    y = plot_detections(image,detections)
    return y

app = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil",height=500),
    outputs=gr.Image(type="pil",height=500),
    title="RF-DETR Nano Package Detection")

app.launch()