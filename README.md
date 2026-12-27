AgriVision AI: Intelligent Plant Disease Detection & Analysis System

A Streamlit web application for analyzing plant leaf health using computer-vision color/stress mapping and Groq Vision AI for disease diagnosis, treatment recommendations, and formatted PDF report export.

Features
Built-in Sample & Custom Upload: Test immediately with the included samples/tomato_early_blight.jpg sample or upload your own JPG/JPEG/PNG leaf image.
Visual Leaf & Stress Mapping: Displays the original leaf image, a color-coded Stress & Lesion Map (Green = healthy tissue, Yellow = chlorosis/yellowing, Red = necrotic/brown spots), and a grayscale view.
Pixel & Health Metrics: Calculates image dimensions, total pixels, average RGB, healthy green %, yellowing %, necrotic spot %, and an overall severity status (Healthy, Mild Stress, Moderate Disease, Severe Infection).
AI Disease Diagnosis & Treatment Plan: Uses Groq Vision (qwen/qwen3.8-27b, with automatic fallback to meta-models/muse-spark-open or llama-3.3-70b-versatile) to identify the plant, diagnose diseases, explain likely causes, and recommend organic/chemical treatments and prevention tips.
Formatted PDF Report Export: Downloads a styled agrivision_report.pdf containing the metrics table, side-by-side leaf & stress images, and formatted diagnosis sections.

Project Structure
text
agrivision_ai/
├── app.py
├── requirements.txt
├── README.md
└── samples/
    └── tomato_early_blight.jpg
Setup & Run Locally

Install dependencies

powershell
pip install -r requirements.txt

Run the Streamlit app

powershell
streamlit run app.py

Use the app

Open http://localhost:8501 in your browser.
Paste your GROQ_API_KEY into the Settings sidebar (or set $env:GROQ_API_KEY in PowerShell before running).
Optionally enter a Crop / Plant Name hint in the sidebar.
Click Analyze Disease with AgriVision AI and then Download Full Report (.pdf).
Model Configuration
The default Groq Vision model is defined in GROQ_VISION_MODEL at the top of app.py (currently qwen/qwen3.8-27b) and can also be changed in the sidebar.
Check current supported models at: https://console.groq.com/docs/models