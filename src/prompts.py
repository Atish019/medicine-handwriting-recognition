"""Prompt shared by zero-shot inference, SFT and the RL environment (no heavy imports)."""

PROMPT = (
    "This image is a crop of ONE handwritten medicine name from a doctor's prescription. "
    "Transcribe exactly what is written, including any dose number or hyphen. "
    "Reply with the transcription only."
)
