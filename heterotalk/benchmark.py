"""Dataset settings and test splits shared by generation and evaluation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    model_name: str
    vertex_dim: int
    fps: int
    audio_pad: int
    codebook_size: int
    codebook_depth: int
    subjects: tuple

    def styles_for(self, speaker):
        return (speaker,) if speaker in self.subjects else self.subjects


DATASETS = {
    "biwi": DatasetSpec(
        "BIWI", 70110, 25, 2, 64, 4,
        ("F2", "F3", "F4", "M3", "M4", "M5"),
    ),
    "vocaset": DatasetSpec(
        "vocaset", 15069, 30, 0, 128, 2,
        (
            "FaceTalk_170728_03272_TA",
            "FaceTalk_170904_00128_TA",
            "FaceTalk_170725_00137_TA",
            "FaceTalk_170915_00223_TA",
            "FaceTalk_170811_03274_TA",
            "FaceTalk_170913_03279_TA",
            "FaceTalk_170904_03276_TA",
            "FaceTalk_170912_03278_TA",
        ),
    ),
}


VOCA_TEST_SPEAKERS = ("FaceTalk_170809_00138_TA", "FaceTalk_170731_00024_TA")


def test_clips(dataset):
    """Yield the recording stem, template subject and expected motion styles."""
    spec = DATASETS[dataset]
    if dataset == "biwi":
        speakers = spec.subjects
        sentences = [f"e{i:02d}" for i in range(37, 41)]
    else:
        speakers = VOCA_TEST_SPEAKERS
        sentences = [f"sentence{i:02d}" for i in range(21, 41)]
    for speaker in speakers:
        for sentence in sentences:
            yield f"{speaker}_{sentence}", speaker, spec.styles_for(speaker)
