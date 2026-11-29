"""Switch telemetry off and stay offline. Call before importing the model libraries:
huggingface_hub reads these variables when it is imported."""
import os


def apply_offline_env(offline: bool = True) -> None:
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    import onnxruntime

    onnxruntime.disable_telemetry_events()
