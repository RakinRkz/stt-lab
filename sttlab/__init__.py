"""sttlab - R&D harness for comparing on-device speech-to-text engines."""
import os

# This is an evaluation harness for *local* STT, so default to no phoning home.
# Export the variable yourself before running if you want different behaviour.
os.environ.setdefault("CACTUS_TELEMETRY", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

__version__ = "0.1.0"
