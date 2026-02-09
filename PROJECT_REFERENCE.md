# HeartWatch AI - Project Reference Guide

This document provides a quick reference for understanding and updating the HeartWatch AI demo.

---

## Project Overview

**Purpose:** AI-powered 12-lead ECG analysis demo on HuggingFace Spaces
**URL:** https://huggingface.co/spaces/AshkanTaghipour/HeartWatchAI
**Direct App:** https://ashkantaghipour-heartwatchai.hf.space

**Features:**
- 77-class ECG diagnosis
- LVEF < 40% prediction
- LVEF < 50% prediction
- 5-year AFib risk prediction
- Interactive ECG visualization

---

## File Structure

```
HeartWatchAI/
├── app.py                 # Gradio UI (main entry point)
├── inference.py           # Model loading & prediction
├── visualization.py       # Plotting functions
├── class_names.json       # 77 diagnosis class labels
├── requirements.txt       # Python dependencies
├── README.md              # HuggingFace Space config (YAML header)
├── .gitignore
├── PROJECT_REFERENCE.md   # This file
└── demo_data/
    └── samples/           # Sample ECG files (.npy)
        ├── Normal_Sinus_Rhythm.npy
        ├── Atrial_Flutter.npy
        └── Ventricular_Tachycardia.npy
```

---

## Module Details

### 1. `app.py` - Gradio Interface

**Purpose:** Main application entry point, defines the web UI

**Key Functions:**
| Function | Purpose | Line ~|
|----------|---------|-------|
| `load_inference_engine()` | Loads models (called once) | 44-52 |
| `get_sample_ecgs()` | Returns list of sample ECG files | 55-71 |
| `analyze_ecg()` | Core analysis function | 74-132 |
| `analyze_uploaded_file()` | Handles file uploads | 135-148 |
| `analyze_sample_by_name()` | Handles sample selection | 151-166 |
| `create_demo_interface()` | Builds Gradio UI | 169-384 |

**Update Locations:**
- **Add new sample ECGs:** Add description to `SAMPLE_DESCRIPTIONS` dict (line ~37)
- **Change UI layout:** Modify `create_demo_interface()` (line ~169)
- **Change tab order:** Reorder `gr.TabItem` blocks (line ~231+)
- **Modify analysis output:** Edit `analyze_ecg()` function (line ~74)
- **Change styling:** Edit `custom_css` string (line ~175)

---

### 2. `inference.py` - Model Loading & Prediction

**Purpose:** Downloads models from HuggingFace Hub and runs inference

**Key Class:** `DeepECGInference`

**Key Constants:**
| Constant | Value | Purpose |
|----------|-------|---------|
| `MODEL_REPOS` | dict | HuggingFace model repository IDs |
| `EXPECTED_LEADS` | 12 | Number of ECG leads |
| `EXPECTED_SAMPLES` | 2500 | Samples per recording (10s @ 250Hz) |
| `SAMPLING_RATE` | 250 | Hz |
| `MHI_FACTOR` | 1/0.0048 | Signal scaling factor |

**Key Methods:**
| Method | Purpose |
|--------|---------|
| `load_models()` | Downloads & loads all 4 models |
| `preprocess_ecg()` | Prepares signal for inference |
| `predict()` | Runs all 4 models, returns results |
| `predict_diagnosis_top_k()` | Gets top-k diagnoses |

**Update Locations:**
- **Add/change models:** Edit `MODEL_REPOS` dict (line ~58)
- **Change preprocessing:** Edit `preprocess_ecg()` method (line ~185)
- **Change prediction logic:** Edit `predict()` method (line ~261)

**Model Repositories:**
```python
MODEL_REPOS = {
    "diagnosis_77": "heartwise/EfficientNetV2_77_Classes",
    "lvef_40": "heartwise/EfficientNetV2_LVEF_equal_under_40",
    "lvef_50": "heartwise/EfficientNetV2_LVEF_under_50",
    "afib_5y": "heartwise/EfficientNetV2_AFIB_5y",
}
```

---

### 3. `visualization.py` - Plotting Functions

**Purpose:** Creates ECG waveform plots, diagnosis charts, and risk gauges

**Key Functions:**
| Function | Purpose | Returns |
|----------|---------|---------|
| `plot_ecg_waveform()` | 4x3 clinical ECG layout | plt.Figure |
| `plot_diagnosis_bars()` | Horizontal bar chart of diagnoses | plt.Figure |
| `plot_risk_gauges()` | 3 semicircular risk gauges | plt.Figure |
| `generate_thumbnail()` | Lead II preview for gallery | PIL.Image |

**Key Constants:**
- `LEAD_NAMES`: ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1'-'V6']
- `LEAD_LAYOUT`: 4x3 clinical arrangement

**Update Locations:**
- **Change ECG colors/style:** Edit `plot_ecg_waveform()` (line ~33)
- **Change diagnosis bar colors:** Edit color thresholds in `plot_diagnosis_bars()` (line ~135)
- **Change gauge appearance:** Edit `_draw_gauge()` helper (line ~200)

---

### 4. `class_names.json` - Diagnosis Labels

**Purpose:** Maps model output indices to human-readable diagnosis names

**Format:** JSON array of 77 strings (index 0-76)

**Example entries:**
```json
[
    "Sinusal",
    "Regular",
    "Left bundle branch block",
    "Afib",
    ...
]
```

**Update:** Edit this file to change diagnosis display names

---

### 5. `requirements.txt` - Dependencies

**Critical version pins:**
```
pydantic==2.10.6      # Must match for Gradio compatibility
gradio==5.6.0         # Pinned for HuggingFace Spaces
huggingface_hub>=0.16.0,<1.0.0  # Avoid breaking changes
```

**Update:** Be careful changing versions - test locally first

---

### 6. `README.md` - HuggingFace Space Config

**YAML Header (lines 1-12):** Controls Space behavior

```yaml
---
title: HeartWatchAI
emoji: ❤️
colorFrom: red
colorTo: pink
sdk: gradio
sdk_version: 5.6.0    # Must match requirements.txt
app_file: app.py
pinned: false
short_description: AI-powered 12-Lead ECG Analysis
hf_oauth: false
---
```

**Update:** Change `sdk_version` when updating Gradio in requirements.txt

---

### 7. `demo_data/samples/` - Sample ECG Files

**Format:** NumPy arrays (.npy), shape (2500, 12), float32

**Current Samples:**
| File | Source | Description |
|------|--------|-------------|
| Normal_Sinus_Rhythm.npy | MIT-BIH #100 | Healthy rhythm |
| Atrial_Flutter.npy | MIT-BIH #201 | Rapid atrial rhythm |
| Ventricular_Tachycardia.npy | MIT-BIH #207 | Fast ventricular rhythm |

**Add New Sample:**
1. Create .npy file with shape (2500, 12) at 250Hz
2. Place in `demo_data/samples/`
3. Add description to `SAMPLE_DESCRIPTIONS` in app.py
4. Git LFS will track it automatically

---

## Common Update Tasks

### Add a New Sample ECG
1. Create file: `demo_data/samples/New_Sample_Name.npy`
2. Edit `app.py` line ~37: Add to `SAMPLE_DESCRIPTIONS` dict
3. Commit and push

### Change UI Colors/Theme
1. Edit `app.py` line ~175: Modify `custom_css`
2. Edit `app.py` line ~215: Modify header HTML

### Add a New Model
1. Edit `inference.py` line ~58: Add to `MODEL_REPOS`
2. Edit `inference.py` `predict()` method: Add inference logic
3. Edit `app.py` `analyze_ecg()`: Add to results display
4. Edit `visualization.py`: Add visualization if needed

### Change Diagnosis Display
1. Edit `class_names.json`: Modify label text
2. No code changes needed

### Update Dependencies
1. Edit `requirements.txt`
2. Update `README.md` YAML if changing Gradio version
3. Test locally before pushing

---

## Deployment

**Git Remote:** https://huggingface.co/spaces/AshkanTaghipour/HeartWatchAI

**Push Command:**
```bash
git add .
git commit -m "Description of changes"
git push origin main
```

**HF Token (for git push):** Set in git remote URL or use `huggingface-cli login`

**Space Secret:** `HF_TOKEN` must be set in Space settings for model access

---

## Technical Notes

- **Input Shape:** (2500, 12) or (12, 2500) - auto-detected
- **Sampling Rate:** 250 Hz (10 seconds = 2500 samples)
- **Preprocessing:** Signal × MHI_FACTOR (1/0.0048 ≈ 208.33)
- **Output:** Sigmoid probabilities (0-1) for all predictions
- **Inference:** CPU-only (free HuggingFace tier)

---

## Version History

- **V1** (2026-02-09): Initial working release
  - 4 EfficientNetV2 models
  - 3 sample ECGs from MIT-BIH
  - Gradio 5.6.0 interface
