"""minutes: local meeting transcription."""
import os

# ONNX Runtime's own builds send telemetry (device and process information) to Microsoft as
# soon as they start. Only this variable, set before that, stops all of it:
# disable_telemetry_events() comes too late. It is set here, on import of the package, so that
# no entry point can reach ONNX Runtime first.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
