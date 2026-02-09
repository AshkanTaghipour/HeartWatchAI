"""
HeartWatch AI - ECG Analysis Demo
==================================

A Gradio-based web application for AI-powered ECG analysis using DeepECG models.

Features:
- 77-class ECG diagnosis
- LVEF < 40% prediction
- LVEF < 50% prediction
- 5-year AFib risk assessment
- Interactive 12-lead ECG visualization
"""

import os
import logging
import numpy as np
import gradio as gr
from pathlib import Path

# Local imports
from inference import DeepECGInference
from visualization import (
    plot_ecg_waveform,
    plot_diagnosis_bars,
    plot_risk_gauges,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global inference engine
inference_engine = None

# Sample ECG descriptions
SAMPLE_DESCRIPTIONS = {
    "Normal Sinus Rhythm": "A healthy heart rhythm with regular beats originating from the sinus node.",
    "Atrial Flutter": "A rapid but regular atrial rhythm, typically around 250-350 bpm in the atria.",
    "Ventricular Tachycardia": "A fast heart rhythm originating from the ventricles, potentially life-threatening.",
}


def load_inference_engine():
    """Load the inference engine on startup."""
    global inference_engine
    if inference_engine is None:
        logger.info("Loading DeepECG inference engine...")
        inference_engine = DeepECGInference()
        inference_engine.load_models()
        logger.info("Inference engine loaded successfully")
    return inference_engine


def get_sample_ecgs():
    """Get list of sample ECG files from demo_data directory."""
    sample_dir = Path(__file__).parent / "demo_data" / "samples"
    if not sample_dir.exists():
        logger.warning(f"Sample directory not found: {sample_dir}")
        return []

    samples = []
    for npy_file in sorted(sample_dir.glob("*.npy")):
        name = npy_file.stem.replace("_", " ").title()
        samples.append({
            "path": str(npy_file),
            "name": name,
            "description": SAMPLE_DESCRIPTIONS.get(name, "Sample ECG recording")
        })
    logger.info(f"Found {len(samples)} sample ECGs")
    return samples


def analyze_ecg(ecg_signal: np.ndarray, filename: str = "ECG Analysis"):
    """
    Analyze an ECG signal and return all visualizations.

    Args:
        ecg_signal: ECG signal array
        filename: Name to display

    Returns:
        Tuple of (ecg_plot, diagnosis_plot, risk_plot, summary_text)
    """
    engine = load_inference_engine()

    # Run inference
    results = engine.predict(ecg_signal)

    # Generate ECG waveform plot
    ecg_fig = plot_ecg_waveform(ecg_signal, sample_rate=250, title=filename)

    # Generate diagnosis bar chart
    if "diagnosis_77" in results:
        probs = results["diagnosis_77"]["probabilities"]
        class_names = results["diagnosis_77"]["class_names"]
        diagnosis_dict = dict(zip(class_names, probs))
        diagnosis_fig = plot_diagnosis_bars(diagnosis_dict, top_n=10)
    else:
        diagnosis_fig = None

    # Generate risk gauges
    lvef_40 = results.get("lvef_40", 0.0)
    lvef_50 = results.get("lvef_50", 0.0)
    afib_5y = results.get("afib_5y", 0.0)
    risk_fig = plot_risk_gauges(lvef_40, lvef_50, afib_5y)

    # Generate summary text
    inference_time = results.get("inference_time_ms", 0)
    summary = f"""## Analysis Results: {filename}

**Inference Time:** {inference_time:.1f} ms

### Risk Predictions
| Risk Factor | Probability |
|-------------|-------------|
| LVEF < 40% | {lvef_40*100:.1f}% |
| LVEF < 50% | {lvef_50*100:.1f}% |
| 5-year AFib Risk | {afib_5y*100:.1f}% |

### Top 5 Diagnoses
"""
    if "diagnosis_77" in results:
        probs = results["diagnosis_77"]["probabilities"]
        class_names = results["diagnosis_77"]["class_names"]
        top_indices = np.argsort(probs)[::-1][:5]
        for i, idx in enumerate(top_indices, 1):
            prob_pct = probs[idx] * 100
            bar = "█" * int(prob_pct / 10) + "░" * (10 - int(prob_pct / 10))
            summary += f"| {i}. {class_names[idx]} | {bar} {prob_pct:.1f}% |\n"

    return ecg_fig, diagnosis_fig, risk_fig, summary


def analyze_uploaded_file(file):
    """Handle uploaded .npy file."""
    if file is None:
        return None, None, None, "Please upload a .npy file containing ECG data."

    try:
        # In Gradio 4.x with type="filepath", file is a string path
        file_path = file if isinstance(file, str) else file.name
        ecg_signal = np.load(file_path)
        filename = Path(file_path).stem.replace("_", " ").title()
        return analyze_ecg(ecg_signal, filename)
    except Exception as e:
        logger.error(f"Error loading file: {e}")
        return None, None, None, f"Error loading file: {str(e)}"


def analyze_sample_by_name(sample_name: str):
    """Analyze a sample ECG by its name."""
    if not sample_name:
        return None, None, None, "Please select a sample ECG."

    samples = get_sample_ecgs()
    for sample in samples:
        if sample["name"] == sample_name:
            try:
                ecg_signal = np.load(sample["path"])
                return analyze_ecg(ecg_signal, sample["name"])
            except Exception as e:
                logger.error(f"Error loading sample: {e}")
                return None, None, None, f"Error loading sample: {str(e)}"

    return None, None, None, "Sample not found."


def create_demo_interface():
    """Create the Gradio interface."""

    # Get samples at startup
    samples = get_sample_ecgs()
    sample_names = [s["name"] for s in samples]

    # Custom CSS for styling
    custom_css = """
    .gradio-container {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .main-header {
        text-align: center;
        padding: 24px;
        background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
        color: white;
        border-radius: 12px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.5em;
    }
    .main-header p {
        margin: 10px 0 0 0;
        opacity: 0.95;
        font-size: 1.1em;
    }
    .sample-card {
        padding: 16px;
        border-radius: 8px;
        background: #f8f9fa;
        margin: 8px 0;
        border-left: 4px solid #e74c3c;
    }
    .quick-start {
        background: #e8f5e9;
        padding: 16px;
        border-radius: 8px;
        margin: 16px 0;
        border-left: 4px solid #4caf50;
    }
    """

    with gr.Blocks(css=custom_css, title="HeartWatch AI", theme=gr.themes.Soft()) as demo:
        # Header
        gr.HTML("""
        <div class="main-header">
            <h1>❤️ HeartWatch AI</h1>
            <p>AI-Powered 12-Lead ECG Analysis</p>
        </div>
        """)

        # Quick start notice
        gr.HTML("""
        <div class="quick-start">
            <strong>🚀 Quick Start:</strong> Select a sample ECG below and click "Analyze" to see the AI analysis instantly!
        </div>
        """)

        with gr.Tabs() as tabs:
            # Tab 1: Try Sample ECGs (DEFAULT - First Tab)
            with gr.TabItem("🎯 Try Sample ECGs", id=0):
                gr.Markdown("""
                ### Select a Sample ECG
                Choose from our collection of real ECG recordings to see the AI analysis in action.
                """)

                with gr.Row():
                    with gr.Column(scale=1):
                        # Sample selection with radio buttons for better UX
                        if sample_names:
                            sample_radio = gr.Radio(
                                choices=sample_names,
                                value=sample_names[0],
                                label="Available ECG Samples",
                                info="Click on a sample to select it"
                            )

                            # Sample descriptions
                            gr.Markdown("**Sample Descriptions:**")
                            for sample in samples:
                                gr.Markdown(f"- **{sample['name']}**: {sample['description']}")

                            analyze_sample_btn = gr.Button(
                                "🔍 Analyze Selected ECG",
                                variant="primary",
                                size="lg"
                            )
                        else:
                            gr.Markdown("⚠️ No sample ECGs found. Please use the Upload tab.")
                            sample_radio = gr.Radio(choices=[], label="No samples available")
                            analyze_sample_btn = gr.Button("Analyze", interactive=False)

                    with gr.Column(scale=2):
                        sample_summary = gr.Markdown(
                            value="👆 Select a sample and click **Analyze** to see results.",
                            label="Analysis Summary"
                        )

                with gr.Row():
                    sample_ecg_plot = gr.Plot(label="12-Lead ECG Waveform")

                with gr.Row():
                    with gr.Column():
                        sample_diagnosis_plot = gr.Plot(label="Diagnosis Probabilities")
                    with gr.Column():
                        sample_risk_plot = gr.Plot(label="Risk Assessment Gauges")

                if sample_names:
                    analyze_sample_btn.click(
                        fn=analyze_sample_by_name,
                        inputs=[sample_radio],
                        outputs=[sample_ecg_plot, sample_diagnosis_plot, sample_risk_plot, sample_summary]
                    )

            # Tab 2: Upload Your Own ECG
            with gr.TabItem("📤 Upload Your ECG", id=1):
                gr.Markdown("""
                ### Upload Your Own ECG Recording
                Have your own ECG data? Upload it here for analysis.
                """)

                with gr.Row():
                    with gr.Column(scale=1):
                        file_input = gr.File(
                            label="Upload ECG File (.npy)",
                            file_types=[".npy"],
                            type="filepath"
                        )
                        analyze_btn = gr.Button(
                            "🔍 Analyze Uploaded ECG",
                            variant="primary",
                            size="lg"
                        )

                        gr.Markdown("""
                        **Expected Format:**
                        - **File type:** NumPy array (.npy)
                        - **Shape:** (2500, 12) or (12, 2500)
                        - **Leads:** I, II, III, aVR, aVL, aVF, V1-V6
                        - **Duration:** 10 seconds at 250 Hz

                        **Tip:** Use `numpy.save('ecg.npy', signal)` to create compatible files.
                        """)

                    with gr.Column(scale=2):
                        upload_summary = gr.Markdown(
                            value="👆 Upload a .npy file and click **Analyze** to see results.",
                            label="Summary"
                        )

                with gr.Row():
                    upload_ecg_plot = gr.Plot(label="12-Lead ECG Waveform")

                with gr.Row():
                    with gr.Column():
                        upload_diagnosis_plot = gr.Plot(label="Diagnosis Probabilities")
                    with gr.Column():
                        upload_risk_plot = gr.Plot(label="Risk Assessment Gauges")

                analyze_btn.click(
                    fn=analyze_uploaded_file,
                    inputs=[file_input],
                    outputs=[upload_ecg_plot, upload_diagnosis_plot, upload_risk_plot, upload_summary]
                )

            # Tab 3: About
            with gr.TabItem("ℹ️ About", id=2):
                gr.Markdown("""
                ## About HeartWatch AI

                HeartWatch AI is a deep learning-based ECG analysis system powered by state-of-the-art models.

                ### 🧠 AI Models

                | Model | Description |
                |-------|-------------|
                | **77-Class Diagnosis** | Detects 77 different ECG patterns and cardiac conditions |
                | **LVEF < 40%** | Predicts reduced left ventricular ejection fraction |
                | **LVEF < 50%** | Predicts moderately reduced ejection fraction |
                | **5-Year AFib Risk** | Estimates risk of developing Atrial Fibrillation |

                ### 📊 Technical Details

                - **Architecture:** EfficientNetV2 (TorchScript optimized)
                - **Input:** 12-lead ECG, 10 seconds, 250 Hz
                - **Inference:** CPU-optimized for accessibility
                - **Training Data:** Large clinical ECG datasets

                ### ⚠️ Important Disclaimer

                **This is a research demonstration tool.**

                The predictions provided should **NOT** be used for clinical decision-making.
                Always consult qualified healthcare professionals for medical advice and diagnosis.

                ### 📚 References

                - Models based on the DeepECG project
                - Sample ECGs from MIT-BIH Arrhythmia Database (PhysioNet)

                ---
                *Built with Gradio and PyTorch*
                """)

        # Footer
        gr.Markdown("""
        ---
        <center>
        Made with ❤️ for cardiac health research |
        <a href="https://huggingface.co/spaces/AshkanTaghipour/HeartWatchAI">HuggingFace Space</a>
        </center>
        """)

    return demo


# Create and launch the demo
if __name__ == "__main__":
    # Create and launch demo
    demo = create_demo_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
