# PathSnap: Distributed Two-Stage Map-Matching & Route Reconstruction

**PES University (Electronic City Campus) — Team 5 (Section 5C)**

PathSnap is a two-stage machine learning and probabilistic decoding pipeline that snaps noisy urban GPS trajectories onto a directed road network graph (`nodes` and `arcs`) to reconstruct continuous, topologically valid routes.

---

## Team Members

| Member | Name | SRN | Role |
| :--- | :--- | :--- | :--- |
| Member 1 | Syed Junaid Ahmed | `PES2UG24AM166` | Data Preprocessing, Feature Engineering, Stage 1 Pipeline & Bayesian Optimization |
| Member 2 | Sneha N | `PES2UG24AM158` | Exploratory Data Analysis, Baseline Modeling & Validation Metrics |
| Member 3 | Vandana G S | `PES2UG24AM178` | Topological HMM Formulation, Viterbi Decoder & Graph Route Reconstruction |
| Member 4 | Yashwanth Aditya Varma Kalidindi | `PES2UG24AM190` | FastAPI Backend Microservice, Distributed Deployment & Streamlit Evaluator UI |

---

## System Architecture

PathSnap decouples heavy inference from visualization using a distributed two-laptop microservice setup:

1. **Stage 1 — Spatial Candidate Extraction & Calibrated Ensemble**
   - Projects WGS84 coordinates (`EPSG:4326`) to metric UTM (`EPSG:32632`) using `pyproj`.
   - Extracts up to `12` candidate road arcs within a `50.0 m` search radius per GPS observation.
   - Scores candidates using a weighted soft-voting ensemble:
     - `0.40 × LightGBM_tuned`
     - `0.35 × MLP_Neural_Net`
     - `0.25 × Random_Forest`
   - Outputs calibrated emission probabilities for each candidate arc.

2. **Stage 2 — Topological HMM & Viterbi Decoding**
   - Hidden states represent candidate road arcs at each observation step.
   - Enforces directed road-graph adjacency (`to_node == from_node`), self-transitions (`u == v`), and multi-hop shortest-path reachability (`max_hops = 4`, `normalize = True`) to penalize disconnected jumps and produce continuous routes.

3. **Distributed Inference Layer**
   - **Backend (Laptop 1):** FastAPI + Uvicorn server exposing REST endpoints with Pydantic validation.
   - **Frontend (Laptop 2):** Interactive Streamlit dashboard triggering remote evaluation and rendering Folium route overlays (`CartoDB positron` base tiles, dashed red raw GPS trace vs. solid green reconstructed route).

---

## Repository Structure

```text
pathsnap/
├── backend/
│   └── app.py                      # FastAPI microservice & inference endpoints
├── data/
│   └── processed/
│       └── feature_scaler.joblib   # Fitted StandardScaler & feature column metadata
├── models/
│   ├── LightGBM_tuned.joblib       # Optuna-tuned LightGBM model
│   ├── MLP_Neural_Net.joblib       # Trained MLP classifier
│   ├── Random_Forest.joblib        # Trained Random Forest classifier
│   └── hmm_config.json             # Tuned HMM/Viterbi decoder parameters
├── reports/
│   ├── evaluator_test_summary.csv  # Per-trip batch evaluation metrics
│   └── figures/                    # Exported Folium HTML maps & comparison plots
├── src/
│   ├── features.py                 # UTM projection & spatial candidate extraction
│   ├── hmm_viterbi.py              # HMM formulation & Viterbi decoder
│   ├── train_models.py             # Stage 1 multi-model training script
│   ├── tune_model.py               # Bayesian hyperparameter optimization
│   ├── evaluate_submission.py      # End-to-end evaluator_test batch runner
│   └── visualize_eda.py            # EDA & Folium map-generation scripts
├── submissions/
│   └── evaluator_test/             # Generated per-trip .track files & predictions CSV
├── requirements.txt
└── README.md
