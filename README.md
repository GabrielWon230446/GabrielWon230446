### Hi, I'm Gabriel Won 👋

Final-year **Applied Data Science & AI** student at **Breda University of Applied Sciences** (graduating 2027), focused on taking computer vision and machine learning models from training to real-world deployment—whether on physical robots or cross-platform desktop apps.

- 🔭 **Currently exploring:** Real-time robot perception, dynamic visual SLAM (ROS 2 + RTAB-Map), and edge deployment on NVIDIA Jetson.
- 🎯 **Looking for:** A **Data Science, Computer Vision, or ML Engineering graduation internship** starting **February 2027**.
- 📸 **Outside of code:** Wildlife photographer—which is how I ended up building my own AI photo-culling software.

---

### Featured Projects

#### 🦅 [BirdCull](https://github.com/gabrielwon230446/BirdCull) — Open-Source Wildlife Photo Culling App
An end-to-end desktop application that automatically groups burst shots, scores sharpness/exposure, identifies species, and writes metadata to Adobe Lightroom XMP files.
- **Eye & Beak Localisation:** Trained a ResNet50 heatmap model on **~62k deduplicated bird annotations** (NABirds, CUB-200, PASCAL-Part, Ningxia), raising localisation accuracy from **32% to 97%** (within 2% of bird size).
- **Out-of-Distribution Filtering:** Built an uncertainty-based non-bird filter that eliminated **82% (130/158)** of false detections on a real shoot with only **2** false alarms.
- **Cross-Platform Inference:** Shipped a **PySide6** desktop app (Windows & macOS) with automatic hardware dispatch across **CUDA**, **DirectML (ONNX Runtime)**, and **CPU**.

#### 🤖 Dynamic Visual SLAM for Hospital Environments *(Breda Robotics / AI Makerspace)*
A perception pipeline designed to keep mobile robot localisation stable in crowded hospital corridors.
- **Dynamic Object Masking:** Built a **ROS 2 (Jazzy)** node using **YOLO** instance segmentation to mask moving people out of both RGB and depth frames before they reach **RTAB-Map**.
- **Benchmarked Impact:** Reduced visual odometry error (**ATE RMSE**) by **61% to 92%** across high-dynamic sequences on the TUM RGB-D and Bonn RGB-D Dynamic datasets.
- **Deployment & CI/CD:** Containerised CPU/GPU variants with **Docker**, automated builds via **GitHub Actions** to GHCR/Portainer, and drafted an onboard deployment architecture for **TurtleBot 4 + Jetson + OAK-D**.

#### 🌱 Plant Root Phenotyping Pipeline *(NPEC)*
- Trained a **U-Net** segmentation model in TensorFlow/Keras to isolate plant roots in petri dish imagery, and extracted primary root lengths via skeleton graph shortest-path analysis (`skan`, `NetworkX`).
- Ported the architecture and converted trained weights to **PyTorch** with verified numerical parity.

#### 📊 Campus Occupancy Forecasting *(BUas)*
- Built an hourly **LightGBM** forecasting pipeline using time-based and lag features, reducing **WMAPE from 24% to 19%** and automating retraining with **Apache Airflow**.

---

### Tech Stack

- **Languages & Querying:** Python, SQL
- **ML & Computer Vision:** PyTorch, TensorFlow/Keras, LightGBM, OpenCV, YOLO (Ultralytics), U-Net, ONNX Runtime
- **Robotics & SLAM:** ROS 2 (Jazzy), RTAB-Map
- **MLOps, Data & DevOps:** Docker, GitHub Actions, Apache Airflow, MLflow, Git, Linux (WSL), Portainer

---

### Connect

- **LinkedIn:** [www.linkedin.com/in/gabrielwon1145](www.linkedin.com/in/gabrielwon1145)
- **Email:** gabrielwhn@gmail.com
<!--
**GabrielWon230446/GabrielWon230446** is a ✨ _special_ ✨ repository because its `README.md` (this file) appears on your GitHub profile.

Here are some ideas to get you started:

- 🔭 I’m currently working on ...
- 🌱 I’m currently learning ...
- 👯 I’m looking to collaborate on ...
- 🤔 I’m looking for help with ...
- 💬 Ask me about ...
- 📫 How to reach me: ...
- 😄 Pronouns: ...
- ⚡ Fun fact: ...
-->

![BUAS MEDAL](https://custom-icon-badges.herokuapp.com/badge/ADS&AI-1x-orange.svg?logo=silvermedal)
