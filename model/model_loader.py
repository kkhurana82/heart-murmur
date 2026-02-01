import tensorflow as tf
import streamlit as st
from huggingface_hub import hf_hub_download
from config import HF_REPO_ID, HF_MODEL_FILENAME
from utils.logger import setup_logger

logger = setup_logger("ModelLoader")

@st.cache_resource
def load_model():
    import os
    from pathlib import Path

    # Try to load a local copy first (useful for offline / CI and faster startup)
    local_candidates = [
        Path("model files") / HF_MODEL_FILENAME,
        Path("model") / HF_MODEL_FILENAME,
        Path(__file__).resolve().parent.parent / "model files" / HF_MODEL_FILENAME,
        Path(__file__).resolve().parent.parent / "model" / HF_MODEL_FILENAME,
    ]
    for p in local_candidates:
        if p.exists():
            logger.info("Loading model from local file: %s", p)
            model = tf.keras.models.load_model(str(p))
            model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
            logger.info("Model loaded successfully (local)")
            return model

    try:
        logger.info("Downloading model from Hugging Face Hub")

        # Bump the HF hub download timeout in case of slow network
        try:
            import huggingface_hub.constants as hf_constants

            # increase to 60s (default is 10s)
            hf_constants.HF_HUB_DOWNLOAD_TIMEOUT = 60
        except Exception:
            logger.debug("Couldn't adjust huggingface_hub timeout; continuing with defaults")

        model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_MODEL_FILENAME, repo_type="model")

        logger.info("Loading TensorFlow model")
        model = tf.keras.models.load_model(model_path)
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

        logger.info("Model loaded successfully (network)")
        return model

    except Exception as e:
        # Handle network timeouts specifically and try a fallback (disable XET and retry once)
        msg = str(e)
        if "ReadTimeout" in msg or "read operation timed out" in msg.lower():
            logger.warning("ReadTimeout while downloading model; retrying with XET disabled")
            try:
                import huggingface_hub.constants as hf_constants

                hf_constants.HF_HUB_DISABLE_XET = True
                # Retry download once
                model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_MODEL_FILENAME, repo_type="model")

                logger.info("Loading TensorFlow model (after retry)")
                model = tf.keras.models.load_model(model_path)
                model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
                logger.info("Model loaded successfully (after retry)")
                return model
            except Exception as e2:
                logger.exception("Retry after disabling XET failed")
                st.error(
                    "❌ Failed to download model due to network timeout.\n"
                    "Tip: run with a local model file in `model files/` or set the environment variable `HF_HUB_DOWNLOAD_TIMEOUT` to a larger value."
                )
                raise e2

        logger.exception("Failed to load model")
        st.error("❌ Failed to load the ML model. Please try again later.")
        raise e
