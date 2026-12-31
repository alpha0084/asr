"""Stage 3 — speaker diarization (who spoke when) with pyannote."""
from ..config import DIARIZATION_MODEL, DIARIZE_DEVICE, HF_TOKEN
from ..utils import suppress_stderr

_pipeline = None


def _get_pipeline(device: str):
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    if not HF_TOKEN:
        raise RuntimeError(
            "HF_TOKEN is not set. Put a free HuggingFace token in .env — see README."
        )

    with suppress_stderr():                       # mute torchcodec import noise
        import torch
        from pyannote.audio import Pipeline

    license_hint = (
        "You must ACCEPT THE MODEL LICENSE once (while logged in) at:\n"
        "  https://huggingface.co/pyannote/speaker-diarization-community-1\n"
        "Click 'Agree and access repository', then retry."
    )
    try:
        # huggingface_hub renamed use_auth_token -> token; support both.
        try:
            pipe = Pipeline.from_pretrained(DIARIZATION_MODEL, token=HF_TOKEN)
        except TypeError:
            pipe = Pipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=HF_TOKEN)
    except Exception as e:
        raise RuntimeError(
            f"Your HF token works, but access to the model is gated.\n{license_hint}\n"
            f"(original: {type(e).__name__})"
        ) from e

    if pipe is None:
        raise RuntimeError(f"Could not load the diarization model.\n{license_hint}")

    pipe.to(torch.device(device))
    _pipeline = pipe
    return _pipeline


def _turns_from(annotation) -> list:
    turns = [
        {"start": seg.start, "end": seg.end, "speaker": spk}
        for seg, _, spk in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: t["start"])
    return turns


def _run_pipeline(waveform, sr, num_speakers, device):
    """One pyannote run; returns its raw output object."""
    import torch

    pipe = _get_pipeline(device or DIARIZE_DEVICE)
    wf = torch.from_numpy(waveform).unsqueeze(0)   # (1, num_samples)

    kwargs = {}
    if num_speakers:
        kwargs["num_speakers"] = num_speakers

    with suppress_stderr():
        return pipe({"waveform": wf, "sample_rate": sr}, **kwargs)


def _voiceprints_from(output) -> dict:
    """{speaker label: voiceprint} from pyannote's own per-speaker embeddings (rows follow
    speaker_diarization.labels()). Zero-padded or non-finite rows are 'no voiceprint' and left out."""
    import numpy as np
    emb = getattr(output, "speaker_embeddings", None)
    if emb is None:
        return {}
    labels = output.speaker_diarization.labels()
    if len(labels) != len(emb):                     # alignment not provable -> no evidence
        return {}
    out = {}
    for label, row in zip(labels, np.asarray(emb, dtype="float64")):
        if np.isfinite(row).all() and np.linalg.norm(row) > 1e-6:
            out[label] = row
    return out


def diarize_with_voiceprints(waveform, sr, num_speakers: int | None = None, device: str | None = None):
    """diarize_both plus {speaker label: voiceprint}, from the SAME single pipeline run."""
    output = _run_pipeline(waveform, sr, num_speakers, device)
    exclusive = getattr(output, "exclusive_speaker_diarization", None)
    return (_turns_from(getattr(output, "speaker_diarization", output)),
            (_turns_from(exclusive) if exclusive is not None else None), _voiceprints_from(output))


def embed_span(waveform, sr, start: float, end: float):
    """Voiceprint of waveform[start:end] from the embedding model INSIDE the already-loaded diarization
    pipeline (no new model, nothing is loaded here). None when it is unavailable or the span is too short."""
    import numpy as np
    import torch
    model = getattr(_pipeline, "_embedding", None)
    if model is None or sr != model.sample_rate:
        return None
    clip = np.ascontiguousarray(waveform[max(0, int(start * sr)):int(end * sr)], dtype="float32")
    if len(clip) < model.min_num_samples:
        return None
    with torch.inference_mode():
        vec = np.asarray(model(torch.from_numpy(clip)[None, None]))[0].astype("float64")
    return vec if np.isfinite(vec).all() and np.linalg.norm(vec) > 1e-6 else None


def diarize_both(waveform, sr, num_speakers: int | None = None, device: str | None = None):
    """Run the pyannote pipeline ONCE and return (regular_turns, exclusive_turns).

    `exclusive_turns` is pyannote community-1's non-overlapping diarization (each instant assigned to at
    most one speaker) when the installed pipeline exposes it, else None. Both are [{start,end,speaker}]
    sorted by start. Kept as one call so the expensive GPU step isn't run twice.
    """
    output = _run_pipeline(waveform, sr, num_speakers, device)

    # pyannote 4.x returns DiarizeOutput(.speaker_diarization: Annotation) and, on community-1, an
    # .exclusive_speaker_diarization Annotation; older versions return an Annotation directly.
    regular = getattr(output, "speaker_diarization", output)
    exclusive = getattr(output, "exclusive_speaker_diarization", None)
    return _turns_from(regular), (_turns_from(exclusive) if exclusive is not None else None)


def diarize(waveform, sr, num_speakers: int | None = None, device: str | None = None) -> list:
    """Return [{start, end, speaker}] sorted by start time (regular, possibly-overlapping diarization).

    Feeds an in-memory waveform dict (not a file path) so pyannote never touches
    torchcodec. num_speakers pins the count (e.g. 2 for a 1:1 call) if known.
    """
    regular, _ = diarize_both(waveform, sr, num_speakers=num_speakers, device=device)
    return regular
