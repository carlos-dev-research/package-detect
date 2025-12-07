# package-detect

A research project to evaluate RF-DETR object detection models for detecting packages. The goal is to study model performance on package detection tasks.

## Motivation

Accurate package detection is a foundational step in logistics and warehouse automation. This project demonstrates a systematic approach to selecting, training, and evaluating object detection models.

## Methodology

1. **Data Collection**  
   Identify and prepare datasets suitable for package detection. For this project we will use a Roboflow Universe published Dataset [Packages V4](https://universe.roboflow.com/ammar-s/packages-v4)

2. **Model Selection**  
   We chose RF-DETR for this project, which uses an attention-based detection mechanism and does not rely on anchor boxes. According to Roboflow benchmarks, it performs well on COCO metrics and is suitable for real-time object detection. See [Benchmarks](https://rfdetr.roboflow.com/1.3.0/learn/benchmarks/)

3. **Fine-Tuning Pipeline**  
   Train model using current dataset. See [Notebook](./fine-tunning.ipynb)

4. **Evaluation**  
   Benchmark models using metrics such as precision, recall and mean Average Precision (mAP).

![Metrics](./images/metrics_plot.png)

5. **Deployment**  
   Deploy the model as gradio UI to be used by others ([Script](./deploy.py))

![Image](./images/gradio.png)

## Resources
- [Dataset](https://universe.roboflow.com/ammar-s/packages-v4)
- [Training Guide](https://rfdetr.roboflow.com/develop/learn/train/)

## Notes
- The models and libraries used are subject to their own license agreements.