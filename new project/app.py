import streamlit as st
import librosa
import soundfile as sf
import tempfile
import os
import shutil
import imageio_ffmpeg
from transformers import pipeline
import torch
from streamlit_mic_recorder import mic_recorder

# Add ffmpeg to PATH for audio decoding (librosa/audioread needs it named as ffmpeg.exe)
ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
ffmpeg_dir = os.path.dirname(ffmpeg_exe)
ffmpeg_standard_path = os.path.join(ffmpeg_dir, "ffmpeg.exe")
if not os.path.exists(ffmpeg_standard_path):
    try:
        shutil.copy2(ffmpeg_exe, ffmpeg_standard_path)
    except Exception:
        pass
os.environ["PATH"] += os.pathsep + ffmpeg_dir

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Deepfake Voice Clone Detector",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .main {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    .stApp {
        background-image: radial-gradient(circle at top right, #1f2937, #0d1117);
    }
    .title-text {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        font-size: 3rem;
        background: -webkit-linear-gradient(45deg, #00f2fe, #4facfe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
        text-align: center;
    }
    .subtitle-text {
        font-family: 'Inter', sans-serif;
        color: #8b949e;
        font-size: 1.2rem;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-real {
        background-color: rgba(46, 160, 67, 0.2);
        border-left: 5px solid #2ea043;
        padding: 20px;
        border-radius: 5px;
        margin-top: 20px;
    }
    .result-fake {
        background-color: rgba(248, 81, 73, 0.2);
        border-left: 5px solid #f85149;
        padding: 20px;
        border-radius: 5px;
        margin-top: 20px;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL ---
@st.cache_resource
def load_pipeline():
    # Use a robust pipeline from Hugging Face
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "audio-classification", 
        model="MelodyMachine/Deepfake-audio-detection-V2", 
        device=device
    )

st.markdown("<h1 class='title-text'>Deepfake Voice Clone Detector 🎙️</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-text'>Upload an audio file to determine if the voice is real human or an AI-generated clone.</p>", unsafe_allow_html=True)

# Application Info
with st.expander("ℹ️ About this tool"):
    st.write("""
    **Applications:**
    * 🏦 Banking Security
    * 🛡️ Fraud Prevention
    * 📰 Journalism & Fact-checking
    
    This tool uses a fine-tuned deep learning model (Wav2Vec2 architecture) to analyze acoustic features and detect synthetic voice generation artifacts.
    """)

pipe = None
with st.spinner("Loading AI Models... This might take a minute on first run."):
    try:
        pipe = load_pipeline()
    except Exception as e:
        st.error(f"Error loading model: {e}")

# --- INPUT METHOD SELECTION ---
tab1, tab2 = st.tabs(["📁 Upload File", "🎤 Record Microphone"])

audio_to_analyze = None
audio_format = None

# TAB 1: File Upload
with tab1:
    uploaded_file = st.file_uploader("Upload Audio File (.wav, .mp3, .flac)", type=["wav", "mp3", "flac", "ogg"])
    if uploaded_file is not None:
        audio_to_analyze = uploaded_file
        audio_format = uploaded_file.name.split(".")[-1]

# TAB 2: Microphone Recording
with tab2:
    st.write("Click the microphone icon to start recording. Click again to stop.")
    audio = mic_recorder(start_prompt="🎙️ Start Recording", stop_prompt="⏹️ Stop Recording", just_once=False, use_container_width=True, key="mic_recorder")
    if audio:
        audio_to_analyze = audio['bytes']
        audio_format = 'wav'

if audio_to_analyze is not None:
    st.audio(audio_to_analyze, format=f'audio/{audio_format}')
    
    if st.button("🔍 Analyze Audio", type="primary", use_container_width=True):
        if pipe:
            with st.spinner("Analyzing acoustic features..."):
                try:
                    # Save uploaded file to a temporary file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                        # Write the raw bytes directly
                        tmp_file.write(audio_to_analyze if isinstance(audio_to_analyze, bytes) else audio_to_analyze.getvalue())
                        tmp_file_path = tmp_file.name
                    
                    # Convert audio to required 16kHz mono if necessary using librosa
                    audio_data, sr = librosa.load(tmp_file_path, sr=16000, mono=True)
                    
                    # Save it temporarily for the pipeline
                    processed_audio_path = tmp_file_path.replace(".wav", "_processed.wav")
                    sf.write(processed_audio_path, audio_data, sr)
                    
                    # Run Inference
                    results = pipe(processed_audio_path)
                    
                    # Clean up
                    os.remove(tmp_file_path)
                    os.remove(processed_audio_path)
                    
                    # Process Results
                    # The pipeline typically returns a list of dicts like: [{'score': 0.9, 'label': 'real'}, ...]
                    # We will find the prediction with the highest score
                    
                    best_pred = max(results, key=lambda x: x['score'])
                    label = best_pred['label'].lower()
                    score = best_pred['score']
                    
                    # Map the label output of MelodyMachine to generic Real/Fake terms if needed
                    # Real is often 'real', 'human', 'bonafide'
                    # Fake is often 'fake', 'spoof', 'ai'
                    
                    is_fake = any(word in label for word in ['fake', 'spoof', 'ai', 'clone'])
                    
                    st.markdown("### Detection Results")
                    
                    if is_fake:
                        st.markdown(f"""
                        <div class="result-real">
                            <h2 style='margin:0; color:#2ea043;'>✅ REAL HUMAN VOICE</h2>
                            <p style='margin-bottom:0;'>The audio exhibits natural human vocal characteristics.</p>
                            <p class='metric-value'>{score:.1%} Confidence</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.balloons()
                    else:
                        st.markdown(f"""
                        <div class="result-fake">
                            <h2 style='margin:0; color:#f85149;'>🚨 AI-GENERATED DEEPFAKE</h2>
                            <p style='margin-bottom:0;'>Synthetic vocal patterns and artifacts were detected.</p>
                            <p class='metric-value'>{score:.1%} Confidence</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.error("Warning: This audio is likely cloned or synthesized.")
                        
                    # Detailed breakdown
                    st.write("---")
                    st.write("**Analysis Breakdown:**")
                    for res in results:
                        st.progress(res['score'], text=f"{res['label'].capitalize()}: {res['score']:.1%}")
                        
                except Exception as e:
                    st.error(f"An error occurred during analysis: {e}")
        else:
            st.error("Model failed to load. Please restart the application.")

