# 🚗 Number Plate Recognition System

> An intelligent Automatic Number Plate Recognition (ANPR) system built with **YOLOv8**, **PaddleOCR/EasyOCR**, **OpenCV**, and **SQLite** for accurate vehicle license plate detection and text recognition from images, videos, and live camera streams.

---

## 📖 Overview

The **Number Plate Recognition System** is a computer vision application that automates the process of detecting vehicle license plates and extracting their alphanumeric characters. The system combines state-of-the-art object detection with OCR techniques to provide reliable and efficient license plate recognition for real-world scenarios.

The project is designed for applications such as:

* Smart Parking Systems
* Traffic Monitoring
* Toll Collection Automation
* Vehicle Access Control
* Security & Surveillance
* Law Enforcement Assistance

---

## ✨ Key Features

* 🚘 Automatic vehicle number plate detection
* 🔍 High-accuracy plate localization using YOLOv8
* 📝 OCR support using PaddleOCR and EasyOCR
* 🎥 Image, video, and webcam processing
* 📊 SQLite database integration for record storage
* 🧹 OCR text cleaning and validation
* ⚡ Fast real-time inference
* 💻 User-friendly and modular Python implementation

---

## 🛠️ Technology Stack

| Technology | Purpose                       |
| ---------- | ----------------------------- |
| Python     | Programming Language          |
| YOLOv8     | Number Plate Detection        |
| OpenCV     | Image & Video Processing      |
| PaddleOCR  | Optical Character Recognition |
| EasyOCR    | Alternative OCR Engine        |
| SQLite     | Database Storage              |
| NumPy      | Numerical Operations          |

---

## 📂 Project Structure

```text
Number-Plate-Recognition-System/
│
├── anpr_pipeline.py
├── paddle_flag_check.py
├── paddle_inspect.py
├── paddle_onednn_check.py
├── test_paddleocr.py
├── test_paddleocr_det_false.py
├── test_paddleocr_env.py
├── tmp_paddle_info.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/Anbuselvan-04/Number-Plate-Recognition-System.git
```

```bash
cd Number-Plate-Recognition-System
```

### Create Virtual Environment

```bash
python -m venv paddle_env
```

### Activate Environment

**Windows**

```bash
paddle_env\Scripts\activate
```

**Linux / macOS**

```bash
source paddle_env/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

Run the ANPR pipeline:

```bash
python anpr_pipeline.py
```

The system will:

1. Load the trained YOLOv8 model
2. Detect vehicle number plates
3. Crop detected plates
4. Extract plate text using OCR
5. Validate the extracted text
6. Store results in the database

---

## 🔄 System Workflow

```text
Input Image / Video / Camera
            │
            ▼
      YOLOv8 Detection
            │
            ▼
    Plate Region Cropping
            │
            ▼
 PaddleOCR / EasyOCR
            │
            ▼
   Text Cleaning & Validation
            │
            ▼
   SQLite Database Storage
            │
            ▼
     Final Detection Result
```

---

## 📊 Output

The system provides:

* Detected number plate
* Confidence score
* Cropped plate image
* Recognized vehicle number
* Timestamp
* Database record

---

## 🎯 Future Improvements

* Multi-vehicle tracking
* Vehicle type classification
* Speed estimation
* Cloud database integration
* REST API support
* Web dashboard
* Mobile application
* Automatic alert generation

---

## 👨‍💻 Author

**Anbuselvan R**

Computer Science & Engineering Student

GitHub: https://github.com/Anbuselvan-04

---


## ⭐ Support

If you found this project useful:

* ⭐ Star this repository
* 🍴 Fork the project
* 🛠️ Contribute improvements
* 📢 Share your feedback

---

**Building intelligent vision systems with AI and Computer Vision.**
