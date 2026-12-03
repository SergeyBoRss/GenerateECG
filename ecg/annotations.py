import numpy as np
from physiokit.ecg.defines import EcgSegment

from .models import EcgResult

WAVE_STYLES = {
    "P": (EcgSegment.p_wave, "green"),
    "QRS": (EcgSegment.qrs_complex, "red"),
    "T": (EcgSegment.t_wave, "blue"),
}


def extract_annotations(segments: np.ndarray) -> list[dict[str, int | str]]:
    if segments.size == 0:
        return []

    edges = np.concatenate(
        (
            [0],
            np.flatnonzero(segments[1:] != segments[:-1]) + 1,
            [len(segments)],
        ),
    )
    classes = {int(code): name for name, (code, _) in WAVE_STYLES.items()}
    annotations: list[dict[str, int | str]] = []
    for onset, offset in zip(edges[:-1], edges[1:]):
        wave_class = classes.get(int(segments[onset]))
        if wave_class is not None:
            annotations.append(
                {
                    "onset": int(onset),
                    "offset": int(offset),
                    "class": wave_class,
                },
            )
    return annotations


def get_annotations(result: EcgResult) -> list[dict[str, int | str]]:
    if not result.components:
        return extract_annotations(result.segments)
    return sorted(
        (
            annotation
            for component in result.components.values()
            for annotation in get_annotations(component)
        ),
        key=lambda annotation: (int(annotation["onset"]), str(annotation["class"])),
    )


def extract_boundaries(segments: np.ndarray) -> dict[str, np.ndarray]:
    boundaries = {}
    for name, (segment_code, _) in WAVE_STYLES.items():
        in_wave = segments == int(segment_code)
        boundaries[f"{name} onset"] = np.flatnonzero(~in_wave[:-1] & in_wave[1:]) + 1
        # Конец — первый отсчёт после участка волны.
        boundaries[f"{name} offset"] = np.flatnonzero(in_wave[:-1] & ~in_wave[1:]) + 1
    return boundaries


def make_ecg_lines(boundaries: dict[str, np.ndarray]) -> list[tuple[int, str]]:
    return sorted(
        (int(position), color)
        for name, (_, color) in WAVE_STYLES.items()
        for edge in ("onset", "offset")
        for position in boundaries[f"{name} {edge}"]
    )


def get_boundaries(result: EcgResult) -> dict[str, np.ndarray]:
    if result.components:
        boundaries = [get_boundaries(part) for part in result.components.values()]
        return {
            name: np.sort(np.concatenate([part[name] for part in boundaries]))
            for name in boundaries[0]
        }
    with_previous = np.concatenate(([result.segment_before_start], result.segments))
    return {
        name: positions - 1
        for name, positions in extract_boundaries(with_previous).items()
    }
