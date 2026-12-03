import argparse
from functools import partial
from pathlib import Path

from ecg.batch import RecordGenerator, generate_dataset
from ecg.config import EcgConfig
from ecg.generation import generate_record
from ecg.morphology import MORPHOLOGY_PRESETS
from ecg.nosologies.av_block import generate_record as generate_av_block
from ecg.nosologies.av_block_3 import generate_record as generate_av_block_3


def parse_ratio(value: str) -> tuple[int, int]:
    try:
        n, m = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Ожидается отношение N:M, например 3:1",
        ) from exc
    if n < 1 or not 0 <= m <= n:
        raise argparse.ArgumentTypeError("Для N:M требуется N >= 1 и 0 <= M <= N")
    return n, m


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = EcgConfig()
    parser = argparse.ArgumentParser(
        description=(
            "Генерация ЭКГ из диапазонов параметров; "
            "MIN = MAX фиксирует значение на запись."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--nosology",
        choices=("normal", "av_block", "av_block_3"),
        default="normal",
        help="Генератор: обычная ЭКГ, периодическое выпадение QRS/T или АВ-блокада III",
    )
    parser.add_argument(
        "--ratio",
        type=parse_ratio,
        metavar="N:M",
        help="Для av_block: из N циклов M содержат только P",
    )
    parser.add_argument(
        "--p-hr-bpm",
        type=int,
        metavar="HR",
        help="Для av_block_3: ЧСС предсердий",
    )
    range_arguments = (
        ("p", "p_ms", int, "Длительность P, мс"),
        ("t", "t_ms", int, "Длительность T, мс"),
        ("pq", "pq_ms", int, "PQ, мс"),
        ("qrs", "qrs_ms", int, "QRS, мс"),
        ("hr", "hr_bpm", int, "HR, уд/мин"),
        ("p-voltage", "p_voltage", float, "Амплитуда P"),
        ("q-depth", "q_depth", float, "Глубина Q; без аргумента — из формы QRS"),
        ("r-height", "r_height", float, "Высота R; без аргумента — из формы QRS"),
        ("s-depth", "s_depth", float, "Глубина S; без аргумента — из формы QRS"),
        ("t-height", "t_height", float, "Высота T"),
        ("p-lean", "p_lean", float, "Наклон P"),
        ("t-lean", "t_lean", float, "Наклон T"),
        (
            "s-to-qrs-duration-ratio",
            "s_to_qrs_duration_ratio",
            float,
            "Отношение длительности S к QRS; без аргумента — из формы QRS",
        ),
        (
            "noise-amplitude",
            "noise_amplitude",
            float,
            "Мелкий шум, шаг 0.001; 0 0 отключает",
        ),
        (
            "baseline-wander-amplitude",
            "baseline_wander_amplitude",
            float,
            "Амплитуда дрейфа в долях std чистого сигнала; 0 0 отключает",
        ),
        (
            "baseline-wander-frequency",
            "baseline_wander_frequency",
            float,
            "Частота дрейфа, Гц",
        ),
        (
            "baseline-sine-amplitude",
            "baseline_sine_amplitude",
            float,
            "Амплитуда синусоиды в долях std чистого сигнала; 0 0 отключает",
        ),
        (
            "baseline-sine-frequency",
            "baseline_sine_frequency",
            float,
            "Частота синусоиды, Гц",
        ),
    )
    for flag, dest, value_type, help_text in range_arguments:
        parser.add_argument(
            f"--{flag}-range",
            dest=dest,
            type=value_type,
            nargs=2,
            default=getattr(defaults, dest),
            metavar=("MIN", "MAX"),
            help=help_text,
        )
    qt = parser.add_mutually_exclusive_group()
    qt.add_argument(
        "--qtc-range",
        dest="qtc_ms",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        help=(
            "QTc Fridericia, мс; без QT/QTc аргументов "
            "используются диапазоны из конфига"
        ),
    )
    qt.add_argument(
        "--qt-range",
        dest="qt_ms",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="QT напрямую, мс; вместо выбора QTc",
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        choices=tuple(MORPHOLOGY_PRESETS),
        default=defaults.shapes,
        help="Формы QRS; одна форма фиксирует выбор",
    )
    parser.add_argument(
        "--random-start",
        action=argparse.BooleanOptionalAction,
        default=defaults.random_start,
        help="Случайное начало внутри цикла",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=defaults.duration_s,
        help="Длительность записи, с",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=defaults.sample_rate,
        help="Частота дискретизации, Гц (100–1000)",
    )
    parser.add_argument(
        "--variation-pct",
        type=float,
        default=defaults.variation_pct,
        help="Разброс длительностей и параметров формы каждого цикла, ±%%; 0 отключает",
    )
    parser.add_argument(
        "--amplitude-variation-pct",
        type=float,
        default=defaults.amplitude_variation_pct,
        help="Разброс амплитуд P, Q, R, S, T каждого цикла, ±%% (0–100); 0 отключает",
    )
    parser.add_argument(
        "--rr-std-ms",
        type=float,
        default=defaults.rr_std_ms,
        help="Стандартное отклонение распределения RR, мс; 0 — постоянный RR",
    )
    parser.add_argument(
        "--no-p",
        type=float,
        metavar="PERCENT",
        help=(
            "Вероятность отсутствия P на всей записи, %% (0–100); "
            f"по умолчанию {defaults.no_p} для normal, 0 для нозологий"
        ),
    )
    parser.add_argument(
        "--no-qrs",
        type=float,
        metavar="PERCENT",
        help=(
            "Вероятность отсутствия QRS на всей записи, %% (0–100); "
            f"по умолчанию {defaults.no_qrs} для normal, 0 для нозологий"
        ),
    )
    parser.add_argument(
        "--no-t",
        type=float,
        metavar="PERCENT",
        help=(
            "Вероятность отсутствия T на всей записи, %% (0–100); "
            f"по умолчанию {defaults.no_t} для normal, 0 для нозологий"
        ),
    )
    parser.add_argument(
        "--negative-p",
        type=float,
        default=defaults.negative_p,
        metavar="PERCENT",
        help="Вероятность инверсии P на всей записи, если P присутствует, %% (0–100)",
    )
    parser.add_argument(
        "--negative-qrs",
        type=float,
        default=defaults.negative_qrs,
        metavar="PERCENT",
        help="Вероятность инверсии всего QRS на всей записи, %% (0–100)",
    )
    parser.add_argument(
        "--negative-t",
        type=float,
        default=defaults.negative_t,
        metavar="PERCENT",
        help="Вероятность инверсии T на всей записи, %% (0–100)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Папка набора; по умолчанию outputs/random_ecg для normal, "
            "outputs/<nosology> для нозологий; новые записи добавляются к существующим"
        ),
    )
    parser.add_argument("--count", type=int, default=1, help="Количество новых записей")
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
        help=(
            "Общий seed генератора сидов записей; "
            "если не задан в конфиге, выбирается случайно"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Количество параллельных процессов; 1 — последовательная генерация",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Сохранять signal.png для каждой записи",
    )
    args = parser.parse_args(argv)
    if args.nosology == "av_block":
        if args.ratio is None:
            parser.error("Для --nosology av_block укажите --ratio N:M")
    elif args.ratio is not None:
        parser.error("--ratio применяется только с --nosology av_block")
    if args.nosology == "av_block_3":
        if args.p_hr_bpm is None or args.p_hr_bpm <= 0:
            parser.error("Для --nosology av_block_3 укажите --p-hr-bpm > 0")
    elif args.p_hr_bpm is not None:
        parser.error("--p-hr-bpm применяется только с --nosology av_block_3")
    for name in ("no_p", "no_qrs", "no_t"):
        value = getattr(args, name)
        if value is None:
            value = getattr(defaults, name) if args.nosology == "normal" else 0.0
        if args.nosology != "normal" and value != 0:
            parser.error(
                f"--{name.replace('_', '-')} должен быть 0 для нозологий: "
                "удаление волн задаёт выбранный генератор",
            )
        setattr(args, name, value)
    if args.output_dir is None:
        folder = "random_ecg" if args.nosology == "normal" else args.nosology
        args.output_dir = Path("outputs") / folder
    overrides = {
        dest: tuple(getattr(args, dest))
        for _, dest, _, _ in range_arguments
        if getattr(args, dest) is not None
    }
    if args.qt_ms is not None:
        qt_bounds, qtc_bounds = tuple(args.qt_ms), None
    elif args.qtc_ms is not None:
        qt_bounds, qtc_bounds = None, tuple(args.qtc_ms)
    else:
        qt_bounds = defaults.qt_ms
        qtc_bounds = defaults.qtc_ms if qt_bounds is None else None
    args.config = EcgConfig(
        **overrides,
        seed=args.seed,
        duration_s=args.duration,
        sample_rate=args.sample_rate,
        random_start=args.random_start,
        variation_pct=args.variation_pct,
        amplitude_variation_pct=args.amplitude_variation_pct,
        rr_std_ms=args.rr_std_ms,
        qt_ms=qt_bounds,
        qtc_ms=qtc_bounds,
        shapes=tuple(args.shapes),
        no_p=args.no_p,
        no_qrs=args.no_qrs,
        no_t=args.no_t,
        negative_p=args.negative_p,
        negative_qrs=args.negative_qrs,
        negative_t=args.negative_t,
    )
    try:
        args.config.validate()
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    record_generator: RecordGenerator = generate_record
    if args.nosology == "av_block":
        record_generator = partial(generate_av_block, ratio=args.ratio)
    elif args.nosology == "av_block_3":
        record_generator = partial(generate_av_block_3, p_hr_bpm=args.p_hr_bpm)
    try:
        meta_path = generate_dataset(
            args.config,
            args.output_dir,
            count=args.count,
            workers=args.workers,
            save_images=args.save_images,
            record_generator=record_generator,
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Общая таблица: {meta_path}")


if __name__ == "__main__":
    main()
