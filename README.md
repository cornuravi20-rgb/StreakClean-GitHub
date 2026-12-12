# StreakClean

Satellite trail detection and removal for astronomical images.

- **Detection:** Specula, a U-Net (482k parameters) that marks trail pixels.
- **Restoration:** trail subtraction with refinement steps and star repair.

## Folders
- `app/` – the web app (`streamlit run app.py`)
- `backend/` – pipeline, data generators, training and evaluation code
- `models/` – trained models: Specula IV-R (default) and Specula V-R

## Data
Training data is not included (too large, and some sources do not allow redistribution).
Sources: ASTA, StreaksYolo (CC BY 4.0), DeepSpaceYolo (CC BY-NC-ND, used privately only).
