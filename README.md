<p align="center">
  <img src="assets/OvaDSS.png" width="100%"
       alt="OvaDSS Clinical Decision Support System">
</p>

# Clinical-Decision-Support-System-for-Ovarian-Tumour-Classification-Using-Ultrasound-Images
This project explores how deep learning and explainable AI can be used to support the analysis of ovarian ultrasound images. It combines automatic lesion segmentation, tumour classification and visual explanations in a web-based application.
The main idea is to identify the suspected tumour region first and then classify that region, rather than asking the classifier to make its prediction from the entire ultrasound image. The system also generates Grad-CAM heatmaps so that users can see which image regions influenced a prediction.

This is an academic research prototype. It is not a medical device and has not been validated for use in clinical diagnosis.

## What the project does

The application takes an ovarian ultrasound image and processes it through the following stages:

1. The input image is resized and preprocessed.
2. A U-Net++ model with a ResNet34 encoder predicts a lesion mask.
3. The predicted mask is used to locate and crop a region of interest (ROI).
4. An EfficientNetV2-M model classifies the ROI into one of eight categories.
5. Grad-CAM generates a heatmap for the predicted class.
6. The application displays the prediction, class probabilities, confidence, lesion area and visual outputs.

The project also includes a research component called **Lesion-Guided Explainability Verification (LGEV)**. It checks how closely the Grad-CAM activation corresponds to the lesion region and compares the result with simple reference maps, including uniform and centre-focused maps. This is useful because a heatmap should not automatically be treated as proof that a model is focusing on the medically relevant region.

## Tumour categories

The classifier is designed to distinguish the following eight categories:
- Chocolate cyst
- High-grade serous carcinoma
- Mucinous cystadenoma
- Normal ovary
- Serous cystadenoma
- Simple cyst
- Teratoma
- Theca cell tumour

## Models used

| Component | Model | Purpose |
|---|---|---|
| Lesion segmentation | U-Net++ with ResNet34 encoder | Predicts the lesion mask |
| Tumour classification | EfficientNetV2-M | Classifies the lesion-centred ROI |
| Visual explanation | Grad-CAM | Highlights image regions that influence the prediction |
| Explanation assessment | LGEV | Measures the alignment between the heatmap and lesion region |

The predicted segmentation mask is used to create the classifier input. This means that errors in segmentation can affect the final classification, which is an important part of evaluating the complete pipeline.

## Dataset

The experiments use the **Multi-Modality Ovarian Tumor Ultrasound (MMOTU)** dataset.

| Dataset detail | Number |
|---|---:|
| Total labelled samples | 1,639 |
| 2D B-mode images | 1,469 |
| 3D-derived CEUS images | 170 |
| Training samples | 1,169 |
| Validation samples | 235 |
| Test samples | 235 |

The data was divided using a grouped, stratified 70:15:15 split. The dataset does not provide per-image patient identifiers, so the split should not be described as strictly patient-disjoint.

Please obtain the dataset from its authorised source and follow its access and usage conditions. The dataset itself may not be included in this GitHub repository.

## Results

The following results are from the held-out test evaluation reported in the project study.

### Classification

| Metric | Result |
|---|---:|
| Accuracy | 81.70% |
| Macro precision | 0.7657 |
| Macro recall | 0.7883 |
| Macro F1-score | 0.7725 |
| Weighted F1-score | 0.8183 |

The headline classification result uses 8-way test-time augmentation.

### Segmentation

| Metric | Result |
|---|---:|
| Dice coefficient | 0.8485 |
| Intersection over Union (IoU) | 0.7757 |
| Pixel accuracy | 0.9690 |

### Grad-CAM and LGEV

For lesion-class samples in the test set, the reported mean values included:

| Measure | Result |
|---|---:|
| Lesion activation ratio (LAR) | 0.731 |
| Heatmap Dice | 0.362 |
| Heatmap IoU | 0.229 |
| Pointing-game score | 0.865 |

One important observation from the study is that Grad-CAM activation was often located within the predicted lesion region, but it did not consistently perform better than a centre-focused reference map. For this reason, the heatmaps are presented as supporting visual information rather than evidence that a prediction is correct.

### B-mode and CEUS

The study also evaluated the models separately on B-mode and contrast-enhanced ultrasound (CEUS) images. The segmentation Dice scores were 0.8504 for B-mode and 0.8382 for CEUS.

The modality-wise evaluation used a different input and evaluation setup from the main ROI-based classification experiment. These results should therefore be interpreted separately.

## Web application

The web application is built with Flask. Its main sections include:

- Home page
- User registration and login
- Dashboard showing model evaluation information
- Ultrasound image upload
- Prediction results and class probabilities
- Segmentation and Grad-CAM visualisations
- Logout and session handling

The documented prediction endpoint accepts an uploaded image, runs the inference pipeline and returns the result as JSON. The implementation described in the project report has a 16 MB upload limit.

## Technologies

| Area | Tools and frameworks |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Classification | EfficientNetV2-M |
| Segmentation | U-Net++ / ResNet34 |
| Model libraries | timm, segmentation-models-pytorch |
| Image processing | OpenCV |
| Web backend | Flask |
| Frontend | HTML, CSS, JavaScript, Bootstrap |
| Database | MySQL |
| Explainability | Grad-CAM and LGEV |



## Running the project

The commands below provide a starting point. Check the actual backend entry-point filename and configuration in the repository before running the application.

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\\Scripts\\activate
```

### 3. Install dependencies

If a `requirements.txt` file is available:

```bash
pip install -r requirements.txt
```

The implementation uses PyTorch, Flask, OpenCV, timm, segmentation-models-pytorch and MySQL Connector, among other dependencies. Use the versions specified by the project files where available.

### 4. Prepare the model files and database

The project report refers to these trained checkpoints:

```text
unetpp_best.pth
efficientnetv2_best.pth
```

Place the checkpoints in the locations expected by the backend. Configure the MySQL connection using your local settings. Do not commit database passwords, private configuration files or other credentials to GitHub.

### 5. Start the application

If the backend entry point is `app.py`, run:

```bash
python app.py
```

If the entry-point file has a different name, use that file instead.

**Note:** The application will not be able to run predictions unless the required model checkpoints and dependencies are available. Dataset and model files may be too large to store directly in a normal GitHub repository. If they are not included, provide access instructions separately.

## Team

This project was developed by the following team members:

| Name | Responsibility | Contribution |
|---|---|---|
| **B. Balaji** | Deep Learning and Explainable AI | Worked on the deep-learning pipeline, model development and evaluation, Grad-CAM visualisation, and LGEV-based explanation analysis. |
| **K. Surya Akhil Varma** | Dataset and Preprocessing | Worked on dataset organisation, image and mask preprocessing, and preparing the data for model development. |
| **K. Yuva Sankar** | Backend Development | Worked on the Flask backend and the integration of the model inference workflow with the web application. |
| **Navya Sree** | Frontend Development | Worked on the frontend interface and the user-facing pages for image upload and prediction results. |

## Limitations and future work

This work is a research prototype, so its results should be interpreted with care.

- The dataset is limited in size and has an imbalance between tumour categories.
- Some less-represented tumour categories need more samples and further evaluation.
- Segmentation errors can affect the ROI and, in turn, the classification result.
- Grad-CAM alignment does not establish that the model's reasoning is clinically valid.
- The CEUS subset is relatively small; the current evaluation is not external validation on an unseen dataset.
- The application has not been integrated with hospital information systems and is not designed for real-time ultrasound video.

Further work could include testing on independent datasets from multiple centres, improving performance for rare tumour categories, and conducting clinical reader studies.

## Responsible use

This software is intended for academic research and experimentation. It does not provide a confirmed diagnosis or treatment recommendation. Do not use its predictions as the basis for patient-care decisions. Any clinical use would require appropriate external validation, regulatory review and assessment by qualified healthcare professionals.

Please also ensure that any medical images used with the project are obtained lawfully and handled in accordance with applicable privacy, consent and research-ethics requirements.

## Acknowledgements

We acknowledge the MMOTU dataset contributors and the developers of the open-source libraries used in this project.

## Citation

If this project is used in a publication or other academic work, please cite the associated manuscript using its final publication details. Add the DOI or publication link here once it is available.

## License

A license has not yet been specified. Please add a `LICENSE` file once the project owners have decided how the code may be used and distributed.
"""
out = Path("/mnt/data/README_human_style.md")
out.write_text(readme, encoding="utf-8")
print(f"Created: {out} ({out.stat().st_size:,} bytes)")
