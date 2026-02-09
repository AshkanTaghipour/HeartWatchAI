# HeartWatch AI

AI-powered 12-lead ECG analysis using deep learning models.

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/AshkanTaghipour/HeartWatchAI)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

HeartWatch AI is a web-based demo that analyzes 12-lead ECG recordings using state-of-the-art deep learning models. It provides:

- **77-Class ECG Diagnosis**: Detects 77 different cardiac conditions and patterns
- **LVEF < 40% Prediction**: Identifies reduced left ventricular ejection fraction
- **LVEF < 50% Prediction**: Identifies moderately reduced ejection fraction
- **5-Year AFib Risk**: Predicts risk of developing Atrial Fibrillation

## Live Demo

Try the live demo: [HeartWatch AI on HuggingFace Spaces](https://huggingface.co/spaces/AshkanTaghipour/HeartWatchAI)

![HeartWatch AI Demo](https://img.shields.io/badge/Status-Live-brightgreen)

## Features

- Interactive 12-lead ECG visualization with clinical 4×3 layout
- Pre-loaded sample ECGs for quick testing
- Upload your own ECG files (.npy format)
- Real-time inference with probability scores
- Risk assessment gauges for LVEF and AFib

## Installation

### Prerequisites

- Python 3.10+
- HuggingFace account with access to the model repositories

### Local Setup

```bash
# Clone the repository
git clone https://github.com/AshkanTaghipour/HeartWatchAI.git
cd HeartWatchAI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set HuggingFace token (required for model access)
export HF_TOKEN="your_huggingface_token"

# Run the app
python app.py
```

The app will be available at `http://localhost:7860`

## Project Structure

```
HeartWatchAI/
├── app.py                 # Gradio web interface
├── inference.py           # Model loading and prediction
├── visualization.py       # ECG plotting and visualization
├── class_names.json       # 77 diagnosis class labels
├── requirements.txt       # Python dependencies
├── PROJECT_REFERENCE.md   # Developer reference guide
└── demo_data/
    └── samples/           # Sample ECG files
        ├── Normal_Sinus_Rhythm.npy
        ├── Atrial_Flutter.npy
        └── Ventricular_Tachycardia.npy
```

## Input Format

ECG files should be NumPy arrays with:
- **Shape**: `(2500, 12)` or `(12, 2500)`
- **Leads**: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
- **Duration**: 10 seconds at 250 Hz sampling rate
- **Format**: `.npy` file

Example:
```python
import numpy as np

# Your ECG data with shape (2500, 12)
ecg_signal = np.random.randn(2500, 12).astype(np.float32)
np.save('my_ecg.npy', ecg_signal)
```

## Models

This project uses EfficientNetV2 models from the [Heartwise](https://huggingface.co/heartwise) organization:

| Model | Repository |
|-------|------------|
| 77-Class Diagnosis | `heartwise/EfficientNetV2_77_Classes` |
| LVEF < 40% | `heartwise/EfficientNetV2_LVEF_equal_under_40` |
| LVEF < 50% | `heartwise/EfficientNetV2_LVEF_under_50` |
| 5-Year AFib | `heartwise/EfficientNetV2_AFIB_5y` |

**Note**: You need to request access to these models on HuggingFace before using them.

## Sample Data

The demo includes sample ECGs from the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) (PhysioNet):

- **Normal Sinus Rhythm**: Record #100
- **Atrial Flutter**: Record #201
- **Ventricular Tachycardia**: Record #207

## Technical Details

- **Architecture**: EfficientNetV2 (TorchScript optimized)
- **Preprocessing**: Signal scaling with MHI factor (1/0.0048)
- **Inference**: CPU-optimized for accessibility
- **Framework**: PyTorch + Gradio

## Disclaimer

**This is a research demonstration tool.**

- The predictions provided should **NOT** be used for clinical decision-making
- Always consult qualified healthcare professionals for medical advice and diagnosis
- This code is provided "as is" without warranty of any kind

### Code Attribution

This project is heavily based on and adapted from the **[DeepECG_Docker](https://github.com/HeartWise-AI/DeepECG_Docker)** repository by [HeartWise-AI](https://github.com/HeartWise-AI). The original preprocessing logic, model integration patterns, and inference pipeline were derived from their work. Full credit goes to the HeartWise-AI team for the original implementation.

Please refer to the [original repository](https://github.com/HeartWise-AI/DeepECG_Docker) for the complete implementation, documentation, and additional features.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **Original Codebase:** [HeartWise-AI/DeepECG_Docker](https://github.com/HeartWise-AI/DeepECG_Docker) - The core inference and preprocessing logic is adapted from this project. We are grateful to the HeartWise-AI team for making their work available.
- **Models:** EfficientNetV2 models from the [Heartwise](https://huggingface.co/heartwise) organization on HuggingFace
- **Sample ECGs:** [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) via [PhysioNet](https://physionet.org/)
- **Frameworks:** Built with [Gradio](https://gradio.app/) and [PyTorch](https://pytorch.org/)

## Contact

For questions or issues, please open an issue on this repository.
