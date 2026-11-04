# Project Flow

This project has two main workflows: runtime traffic-video monitoring and offline
model training/evaluation. The runtime workflow currently analyzes an uploaded
video; the dashboard's “Latest Camera Data” panel separately reads
`traffic_data.json`.

## Runtime: uploaded video monitoring

```mermaid
flowchart TD
    A[User opens Streamlit dashboard] --> B[Upload traffic video]
    B --> C[Set confidence and alert/confirmation frame delays]
    C --> D[Start video processing]
    D --> E[Load accident detector]
    D --> F[Load vehicle detector]
    D --> G{Trained accident classifier exists?}
    G -- Yes --> H[Load optional accident classifier]
    G -- No --> I[Skip classifier]
    E --> J[Read video one frame at a time]
    F --> K[Detect and track vehicles]
    H --> L[Classify accident evidence]
    I --> M[Use detector evidence only]
    J --> K
    J --> N[Detect accident evidence]
    E --> N
    N --> O[Combine detector/classifier evidence over frames]
    L --> O
    M --> O
    K --> P[Count vehicles and track movement]
    O --> Q{Alert or confirmation conditions met?}
    P --> Q
    Q -- No --> R[Show annotated frame and traffic metrics]
    R --> J
    Q -- Alert only --> S[Show accident warning]
    S --> J
    Q -- Confirmed accident --> T[Save annotated snapshot]
    T --> U[Show incident in dashboard]
    U --> V{Brevo configured and send succeeds?}
    V -- Yes --> W[Email snapshot to recipients]
    V -- No --> X[Show skipped/failed email status]
    T --> Y[Write incidents.json in this run's output folder]
```

The vehicle detector supplies vehicle counts and movement tracking. The custom
accident detector (and classifier, if available) supplies accident evidence.
Confirmation is based on the configured frame delays and the detection evidence;
the dashboard displays the annotated frames, alerts, counts, FPS, and latency.
Confirmed snapshots are stored under `event_snapshots/` in a folder for that
video-processing run.

## Offline: dataset, training, and evaluation

```mermaid
flowchart TD
    A[Collect accident and non-accident images] --> B[Place them in data/train and data/val class folders]
    B --> C[Run prepare_yolo_accident_dataset.py]
    C --> D[Copy images into datasets/accident/images]
    C --> E[Write full-frame accident labels; negatives have no boxes]
    D --> F[accident_dataset.yaml]
    E --> F
    F --> G[Run train_accident_model.py]
    H[YOLO pretrained weights] --> G
    G --> I[Train detector on train split and validate on val split]
    I --> J[Save best checkpoint under runs/accident]
    J --> K[Copy best checkpoint to accident_best.pt]
    K --> L[Dashboard loads trained model when available]
    K --> M[Run evaluate_accident_model.py]
    F --> M
    M --> N[Detection metrics and Ultralytics detection confusion-matrix plots]
    M --> O[Image-level accident/no-accident metrics and CSV]
    N --> P[reports/accident_model_evaluation]
    O --> P
```

Run the application with:

```powershell
python -m streamlit run dashboard.py
```

Prepare data, train, and evaluate with:

```powershell
python prepare_yolo_accident_dataset.py
python train_accident_model.py
python evaluate_accident_model.py
```

The generated detection confusion matrix is
`reports/accident_model_evaluation/validation/confusion_matrix.png`. The
`binary_confusion_matrix.csv` is a separate image-level accident/no-accident
matrix; it is not the object-detection confusion matrix.
