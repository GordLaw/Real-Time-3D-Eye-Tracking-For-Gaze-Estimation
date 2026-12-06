# Real Time 3D Eye Tracking For Gaze Estimation
---

## 1. Files

| File | Purpose |
|---|---|
| `main.cpp` | Starts the program |
| `base_code.py` | Base code used generated |
| `AI_USAGE.md` | Logs of my AI usage for the project |
| `Computer_Vision_1_Final_Project_Report.pdf` | Initial proposal of the project |
| `Computer_Vision_1_3240U_Final_Project_Proposal.pdf` | Final report of the project |
| `face_landmarker.task` | MediaPipe task file for facial landmark detection |

---

## 2. Setup & Installation
1. Clone github repository 
```
git clone https://github.com/GordLaw/Real-Time-3D-Eye-Tracking-For-Gaze-Estimation.git
```
2. Create virtual environment in working directory
```
python -m venv .venv
.venv\Scripts\activate
```
3. Install python requirements
```
pip install -r requirements.txt
```
4. Demoing application
    * Launch application
    ```
    python main.py
    ```
    * Start calibration by pressing c
    Note: this should bring up the calibration window where you have to stare at the targets until completion, make sure your head is still during this process and after for best results

## References
* https://github.com/JEOresearch/EyeTracker/tree/main/Webcam3DTracker 
* https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
* https://en.wikipedia.org/wiki/Foveated_rendering 
* https://www.tobii.com/blog/what-is-foveated-rendering 
* https://support.varjo.com/hc/en-us/what-is-foveated-rendering 
* https://developers.meta.com/vr/documentation/unity/os-fixed-foveated-rendering/ 
* https://blog.vive.com/us/vr-eye-tracking-what-is-it-which-vr-headsets-have-it/ 
* https://www.mdpi.com/2411-5150/5/3/41 
