from dataclasses import replace

import numpy as np
from physiokit.ecg.defines import EcgSegment

from ..config import EcgConfig
from ..ecg_noise import add_ecg_noise
from ..generation import generate_record as generate_base_record
from ..models import EcgResult, SampledParameters


def generate_record(
    parameters: SampledParameters,
    config: EcgConfig,
    *,
    p_hr_bpm: int,
) -> EcgResult:
    if parameters.no_p or parameters.no_qrs or parameters.no_t:
        raise ValueError("Для сложения ритмов нужны исходные P, QRS и T")

    quiet_parameters = replace(
        parameters,
        noise_amplitude=0.0,
        baseline_wander_amplitude=0.0,
        baseline_sine_amplitude=0.0,
    )
    ventricular = generate_base_record(replace(quiet_parameters, no_p=True), config)

    atrial = generate_base_record(
        replace(quiet_parameters, hr_bpm=p_hr_bpm, no_qrs=True, no_t=True), config,
    )
    clean_signal = ventricular.clean_signal + atrial.clean_signal
    signal = add_ecg_noise(
        clean_signal,
        sampling_rate=config.sample_rate,
        noise_amplitude=parameters.noise_amplitude,
        noise_frequency=config.noise_frequency,
        random_state=parameters.seed,
        baseline_wander_amplitude=parameters.baseline_wander_amplitude,
        baseline_wander_frequency=parameters.baseline_wander_frequency,
        baseline_sine_amplitude=parameters.baseline_sine_amplitude,
        baseline_sine_frequency=parameters.baseline_sine_frequency,
    )

    # В одномерной разметке приоритет QRS/T; полная разметка — в components.
    ventricular_waves = (int(EcgSegment.qrs_complex), int(EcgSegment.t_wave))
    segments = ventricular.segments.copy()
    visible_p = (atrial.segments == int(EcgSegment.p_wave)) & ~np.isin(
        segments, ventricular_waves,
    )
    segments[visible_p] = int(EcgSegment.p_wave)
    fiducials = ventricular.fiducials.copy()
    empty = fiducials == 0
    fiducials[empty] = atrial.fiducials[empty]
    previous_segment = ventricular.segment_before_start
    if (
        previous_segment not in ventricular_waves
        and atrial.segment_before_start == int(EcgSegment.p_wave)
    ):
        previous_segment = int(EcgSegment.p_wave)

    return EcgResult(
        clean_signal,
        signal,
        segments,
        fiducials,
        ventricular.beats,
        start_offset_samples=ventricular.start_offset_samples,
        segment_before_start=previous_segment,
        metadata={
            "nosology": "av_block_3",
            "p_hr_bpm": p_hr_bpm,
            "ventricular_hr_bpm": parameters.hr_bpm,
            "p_seed": parameters.seed,
            "p_start_offset_samples": atrial.start_offset_samples,
        },
        components={"atrial": atrial, "ventricular": ventricular},
    )
