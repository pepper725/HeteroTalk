"""Generate facial motion for a dataset's test recordings or a single WAV."""

import argparse
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import librosa
import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor

from heterotalk.model import AUDIO_BACKBONE, AUDIO_REVISION, DATASETS, load_model


VOCA_TEST_SPEAKERS = ("FaceTalk_170809_00138_TA", "FaceTalk_170731_00024_TA")
DEFAULT_TEMPLATE_SUBJECTS = {"biwi": "F2", "vocaset": VOCA_TEST_SPEAKERS[0]}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--checkpoint", type=Path, help="Defaults to checkpoints/heterotalk-<dataset>.pt.")
    parser.add_argument("--wav", type=Path, help="Process one WAV. By default, read the dataset's test recordings.")
    parser.add_argument("--template", type=Path, help="Neutral .npy, .obj, or trusted .pkl. Defaults to the dataset's templates.pkl.")
    parser.add_argument("--template-subject", help="Override the neutral identity from the template dictionary.")
    parser.add_argument("--template-scale", type=float, default=1.0)
    parser.add_argument("--condition", help="Generate a single training speaker's motion style.")
    parser.add_argument("--output", type=Path, help="Output directory for the test split, or a .npy file with --wav.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a device such as cuda:1.")
    parser.add_argument("--audio-backbone", default=AUDIO_BACKBONE, help="XLSR model ID or local folder containing its configuration files.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    spec = DATASETS[args.dataset]
    args.checkpoint = args.checkpoint or root / "checkpoints" / f"heterotalk-{args.dataset}.pt"
    args.data_dir = root / "data" / spec.model_name
    args.template = args.template or args.data_dir / "templates.pkl"
    if args.condition and args.condition not in spec.subjects:
        parser.error(f"Choose --condition from: {', '.join(spec.subjects)}")
    if args.wav is None:
        args.output = args.output or root / "outputs" / args.dataset
        if args.output.is_file() or args.output.suffix.lower() == ".npy":
            parser.error("--output must be a directory for a dataset run.")
    else:
        if not args.wav.is_file():
            parser.error(f"WAV file not found: {args.wav}")
        args.condition = args.condition or spec.subjects[0]
        args.output = args.output or root / "outputs" / f"{args.dataset}.npy"
        if args.output.suffix.lower() != ".npy" or args.output.is_dir():
            parser.error("--output must be a .npy file when using --wav.")
    for name in ("checkpoint", "template"):
        path = getattr(args, name)
        if not path.is_file():
            parser.error(f"--{name} file not found: {path}")
    return args


def test_recordings(dataset, wav_dir):
    if dataset == "biwi":
        speakers = DATASETS["biwi"].subjects
        sentences = [f"e{i:02d}" for i in range(37, 41)]
    else:
        speakers = VOCA_TEST_SPEAKERS
        sentences = [f"sentence{i:02d}" for i in range(21, 41)]
    expected = [
        (wav_dir / f"{speaker}_{sentence}.wav", speaker)
        for speaker in speakers
        for sentence in sentences
    ]
    recordings = [(path, speaker) for path, speaker in expected if path.is_file()]
    if not recordings:
        raise SystemExit(
            f"No {dataset} test recordings found in {wav_dir}. Expected files such as {expected[0][0].name}."
        )
    print(f"Found {len(recordings)} of {len(expected)} test recordings in {wav_dir}.", flush=True)
    return recordings


def template_vertices(path, subject, vertex_dim, scale):
    suffix = path.suffix.lower()
    if suffix == ".npy":
        vertices = np.load(path, allow_pickle=False)
    elif suffix == ".obj":
        with path.open(encoding="utf-8") as template:
            vertices = [fields[1:4] for line in template if (fields := line.split()) and fields[0] == "v"]
    elif suffix == ".pkl":
        if not subject:
            raise ValueError("Pass --template-subject with a trusted templates.pkl file.")
        with path.open("rb") as template:
            templates = pickle.load(template, encoding="latin1")
        if subject not in templates:
            raise ValueError(f"Template subject {subject!r} not found in {path}.")
        vertices = templates[subject]
    else:
        raise ValueError("Template must be a .npy, .obj, or trusted .pkl file.")

    array = np.asarray(vertices, dtype=np.float32)
    if array.shape not in {(vertex_dim,), (1, vertex_dim), (vertex_dim // 3, 3)}:
        raise ValueError(f"Expected {vertex_dim // 3} XYZ vertices. Got template shape {array.shape}.")
    array = array.reshape(1, vertex_dim) * np.float32(scale)
    if not np.isfinite(array).all():
        raise ValueError("Template contains non-finite coordinates.")
    return array


def load_audio(path, processor, device):
    speech, sample_rate = librosa.load(str(path), sr=16000, mono=True)
    if not speech.size or not np.isfinite(speech).all():
        raise ValueError(f"Audio must contain finite samples: {path}")
    return processor(speech, sampling_rate=sample_rate, return_tensors="pt").input_values.to(device)


def save_vertices(path, vertices, fps):
    result = vertices.squeeze(0).cpu().numpy()
    if not np.isfinite(result).all():
        raise RuntimeError(f"Non-finite coordinates generated for {path.name}.")
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / "vertices.npy"
        np.save(temporary, result, allow_pickle=False)
        temporary.replace(path)
    print(f"Saved {result.shape[0]} frames at {fps} fps to {path}.", flush=True)


def main():
    args = parse_args()
    spec = DATASETS[args.dataset]
    if args.wav is None:
        recordings = test_recordings(args.dataset, args.data_dir / "wav")
        output_dir = args.output
    else:
        recordings = [(args.wav, DEFAULT_TEMPLATE_SUBJECTS[args.dataset])]
        output_dir = args.output.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_device = args.device
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested_device)
    identities = {args.template_subject or speaker for _, speaker in recordings}
    templates = {}
    for identity in identities:
        vertices = template_vertices(args.template, identity, spec.vertex_dim, args.template_scale)
        templates[identity] = torch.from_numpy(vertices).to(device)
    revision = AUDIO_REVISION if args.audio_backbone == AUDIO_BACKBONE else None
    processor = Wav2Vec2FeatureExtractor.from_pretrained(args.audio_backbone, revision=revision)
    model = load_model(args.checkpoint, args.dataset, args.audio_backbone, device)
    for wav, speaker in recordings:
        audio = load_audio(wav, processor, device)
        template = templates[args.template_subject or speaker]
        conditions = (speaker,) if speaker in spec.subjects else spec.subjects
        if args.condition:
            conditions = (args.condition,)
        for condition in conditions:
            destination = args.output if args.wav is not None else output_dir / f"{wav.stem}_condition_{condition}.npy"
            save_vertices(destination, model.predict(audio, template, condition), spec.fps)


if __name__ == "__main__":
    main()
