from dataclasses import replace

import numpy as np
from physiokit.ecg.defines import EcgSegment

from ..config import EcgConfig
from ..generation import generate_record as generate_base_record
from ..generation import remove_qrs, remove_t
from ..models import EcgResult, SampledParameters


def generate_record(
    parameters: SampledParameters,
    config: EcgConfig,
    *,
    ratio: tuple[int, int],
) -> EcgResult:
    n, m = ratio
    if n < 1 or not 0 <= m <= n:
        raise ValueError("Для n:m требуется n >= 1 и 0 <= m <= n")
    if parameters.no_p or parameters.no_qrs or parameters.no_t:
        raise ValueError("Для периодического выпадения нужны исходные P, QRS и T")

    rng = np.random.default_rng(parameters.seed)
    p_only = np.zeros(n, dtype=bool)
    p_only[rng.choice(n, size=m, replace=False)] = True

    result = generate_base_record(parameters, config)
    result.metadata.update(
        nosology="av_block",
        ratio=f"{n}:{m}",
        pattern="-".join("P" if absent else "PQRST" for absent in p_only),
    )
    for index, beat in enumerate(result.beats):
        if not p_only[index % n]:
            continue
        section = slice(max(0, beat.start), min(len(result.signal), beat.stop))
        signal = result.clean_signal[section]
        segments = result.segments[section]
        fiducials = result.fiducials[section]
        original_signal = signal.copy()

        remove_qrs(signal, segments, fiducials)
        remove_t(signal, segments, fiducials)
        baseline = segments != int(EcgSegment.p_wave)
        signal[baseline] = 0.0
        segments[baseline] = int(EcgSegment.tp_segment)
        result.signal[section] += signal - original_signal
        if index == 0 and result.segment_before_start != int(EcgSegment.p_wave):
            result.segment_before_start = int(EcgSegment.tp_segment)

        result.beats[index] = replace(
            beat,
            parameters=replace(
                beat.parameters,
                q_depths=[0.0],
                r_heights=[0.0],
                s_presents=[False],
                s_depths=[0.0],
                t_heights=[0.0],
            ),
        )
    return result
