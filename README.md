# package-detect

A research project to evaluate RF_DETR object detection models for detecting packages. The goal is to study model performance.

## Motivation

Accurate package detection is a foundational step in logistics and warehouse automation. This project demonstrates a systematic approach to selecting, training, and evaluating models.

## Methodology

1. **Data Collection**  
   Identify and prepare datasets suitable for package detection.

2. **Model Selection**  
   Research for real time object detection models.

3. **Fine tunning Pipeline**  
   Train model using current dataset.

4. **Evaluation**  
   Benchmark models using metrics such as precision, recall, mAP, and inference speed.

![Metrics](./images/metrics_plot.png)

5. **Deployment**  
   Deploy the model as gradio UI to be used by others ([Script](./deploy.py))

![Image](./images/gradio.png)

## Resources
- [Dataset](https://universe.roboflow.com/ammar-s/packages-v4)
- [Training Guide](https://rfdetr.roboflow.com/develop/learn/train/)

