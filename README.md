# 🌾 Crop Disease Detector

An AI-powered web app that detects diseases in crops by analyzing plant leaf images.
Built to help Pakistani farmers identify crop diseases instantly using their phone camera.

## 🚀 Features
- Upload any plant leaf image
- AI detects disease instantly
- Shows confidence score
- Gives actionable advice
- Supports 38 plant disease classes

## 🛠️ Tech Stack
- Python
- Hugging Face Transformers (`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`)
- Gradio
- PyTorch

## 🌿 Supported Plants
Tomato, Potato, Corn, Apple, Grape, Orange, Peach,
Cherry, Strawberry, Soybean and more! (38 total classes from PlantVillage dataset)

## ▶️ How to Run

1. Install dependencies:
```
pip install -r requirements.txt
```

2. Run the app:
```
python app.py
```

3. Open the link shown in terminal (usually http://127.0.0.1:7860)

## 🚀 Upload to GitHub

1. Create a new repo on github.com
2. Run these commands in your project folder:
```
git init
git add .
git commit -m "Initial commit - Crop Disease Detector"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

## 🇵🇰 Why This Matters for Pakistan
Pakistan's agriculture sector contributes 24% to GDP.
Crop diseases cause billions in losses yearly.
This tool gives instant diagnosis — no expert needed.

## 👨‍💻 Author
Ali Abdullah — 6th Semester ML Project