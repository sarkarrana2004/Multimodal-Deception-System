# MDA System — Multimodal Deception Analysis System

An AI-based facial emotion and behavioral response analysis prototype built with **Streamlit**, **PyTorch**, **OpenCV**, and **WebRTC**. The system performs real-time facial detection, 68-point landmark tracking, biometric head-movement liveness verification, and session-level deception indicator aggregation.

## Key Features

* **Live WebRTC Video Pipeline (Video-Only):** Captures real-time browser camera feeds via `streamlit-webrtc` without requiring microphone or audio input.

* **Biometric Liveness Verification:** Enforces a 4-step head-movement sequence (`LEFT → RIGHT → LEFT → RIGHT`) using 68-point facial landmarks before unlocking analysis.

* **Facial Emotion & Stress Modeling:** Computes frame-level emotion probabilities (**Sadness**, **Disgust**, **Anger**) and a **Facial Stress Index** to derive an instantaneous Deception Indicator:

  $$
  DI_t = \frac{S_t + D_t + A_t + T_t}{4}
  $$

* **Configurable Session Timer (`30s` / `60s` / `120s`):** Automatically stops recording when the selected duration elapses after verification, or allows manual stopping anytime.

* **Interactive Analytics & Session History:**

  * Live telemetry cards, geometric facial coordination metrics, and real-time expression bar chart.

  * Final session summary with **Deception % vs. Trust %** invariance (`Deception% + Trust% = 100%`), Altair donut & bar charts, captured forensic frame, and time-series observation log.

  * SQLite-backed **Session History** audit view.

## Project Structure

```
Multimodal_Deception_System/
├── Master Folder/
│   ├── app.py                              # Main Streamlit application
│   └── saved_models/
│       └── final_20260817_123500/
│           └── best_rafdb_swin_transformer_final.pt   # Trained Swin Transformer weights (Git LFS)
├── modules/                                # Face detection, landmarks & emotion inference
├── database/                               # SQLite telemetry storage & retrieval
├── models/
│   └── lbfmodel.yaml                       # 68-point facial landmark weights
├── requirements.txt                        # Python dependencies
├── .gitignore                              # Excludes local tf_gpu/ environment & temp files
├── LICENSE
└── README.md


```

> **Note:** The local `tf_gpu/` virtual environment is intentionally excluded via `.gitignore` because Python environments are OS- and hardware-specific. Follow the setup steps below to create and activate `tf_gpu` on your machine.

## Installation & Setup (`tf_gpu` Environment)

> **Prerequisites:** **Python 3.10** (tested on **Python 3.10.11**) and **Git LFS**.

> In app.py at line no 42 [alt_dir = r"C:\<OWN PC DIRECTORY>" #YOU HAVE TO USED YOUR OWN PC DIRECTORY IF NEEDED]

### 1. Clone the Repository (with Git LFS)

The trained `.pt` model weights (`~138 MB`) are tracked using **Git LFS**. Make sure Git LFS is installed before cloning:

```
git lfs install
git clone <YOUR_GITHUB_REPO_URL>
cd Multimodal_Deception_System


```

If you already cloned without Git LFS, pull the model file manually:

```
git lfs pull


```

### 2. Create & Activate `tf_gpu`

Create a fresh virtual environment named `tf_gpu` in the project root:

```
python -m venv tf_gpu


```

Activate `tf_gpu`:

* **Windows (PowerShell):**

  ```
  .\tf_gpu\Scripts\Activate.ps1
  
  
  ```

* **Windows (Command Prompt):**

  ```
  tf_gpu\Scripts\activate.bat
  
  
  ```

* **macOS / Linux:**

  ```
  source tf_gpu/bin/activate
  
  
  ```

### 3. Install Dependencies

With `(tf_gpu)` active in your terminal, install all required packages:

```
pip install --upgrade pip
pip install -r requirements.txt


```

## Running the Application

Make sure `(tf_gpu)` is activated, then start the Streamlit server from the project root:

```
python -m streamlit run "Master Folder/app.py" --server.fileWatcherType none


```

Open the local URL shown in the terminal (typically `http://localhost:8501`) in Chrome or Edge.

> **Note for Remote / LAN Access:** Browsers block webcam access on non-HTTPS origins other than `localhost`. To test from another device, expose port `8501` over HTTPS using `ngrok http 8501` or `cloudflared tunnel --url http://localhost:8501`.

## Session Workflow

1. **START SESSION** — Click `▶ START SESSION` and grant browser camera access (`START` on the video widget).

2. **SELECT TIMER** — Choose `30s`, `60s`, or `120s` from the **Session Timer** selector.

3. **START SECURITY VERIFICATION** — Complete the `LEFT → RIGHT → LEFT → RIGHT` head-turn liveness check.

4. **RECORDING & AUTO-STOP** — Live facial emotion telemetry streams and stops automatically when the timer finishes (or click `⏹ STOP SESSION` anytime).

5. **REVIEW RESULTS** — Inspect the final **Deception % / Trust %** breakdown, observation table, pie chart, and bar chart.

## License

## This project is licensed under the **MIT License** — see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.

## Optional: Training & Evaluation Scripts

**Note: If you also want to run the optional training or evaluation scripts (`train_pytorch.py`, `evaluate_official_test.py`), make sure `scikit-learn` and `matplotlib` are installed (or added at the bottom of `requirements.txt`):**

```
pip install scikit-learn matplotlib

```

**Do NOT install `tensorflow`, `librosa`, `sounddevice`, `pyserial`, `mediapipe`, or `opencv-python`, as they are unused in this facial vision architecture and can cause dependency conflicts.**