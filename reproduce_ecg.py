import argparse
import csv
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any

from ecg.config import EcgConfig
from ecg.dataset import save_record
from ecg.generation import generate_record
from ecg.models import EcgResult, SampledParameters
from ecg.nosologies.av_block import generate_record as generate_av_block
from ecg.nosologies.av_block_3 import generate_record as generate_av_block_3

CONFIG_COLUMNS = (
    "sample_rate", "duration_s", "random_start", "variation_pct",
    "amplitude_variation_pct", "rr_std_ms", "noise_frequency",
)


def parse_bool(value: str) -> bool:
    if value.strip().lower() in ("true", "1"):
        return True
    if value.strip().lower() in ("false", "0"):
        return False
    raise ValueError(f"Ожидается True или False, получено {value}")


def parameters_from_row(row: dict[str, str]) -> SampledParameters:
    converters: dict[object, Callable[[str], Any]] = {
        int: int,
        float: float,
        str: str,
        bool: parse_bool,
    }
    values: dict[str, Any] = {}
    for parameter in fields(SampledParameters):
        value = row.get(parameter.name, "")
        if not value:
            raise ValueError(f"В CSV отсутствует параметр {parameter.name}")
        try:
            values[parameter.name] = converters[parameter.type](value)
        except ValueError as exc:
            raise ValueError(f"Некорректный {parameter.name}: {value!r}") from exc
    return SampledParameters(**values)


def config_from_row(
    row: dict[str, str], parameters: SampledParameters,
) -> EcgConfig:
    return EcgConfig(
        seed=parameters.seed,
        sample_rate=int(row["sample_rate"]),
        duration_s=float(row["duration_s"]),
        random_start=parse_bool(row["random_start"]),
        variation_pct=float(row["variation_pct"]),
        amplitude_variation_pct=float(row["amplitude_variation_pct"]),
        rr_std_ms=float(row["rr_std_ms"]),
        noise_frequency=tuple(
            float(value) for value in row["noise_frequency"].split(";")
        ),
        p_lean=(parameters.p_lean, parameters.p_lean),
        s_to_qrs_duration_ratio=(
            parameters.s_to_qrs_duration_ratio, parameters.s_to_qrs_duration_ratio,
        ),
    )


def generate_from_row(
    row: dict[str, str], parameters: SampledParameters, config: EcgConfig,
) -> EcgResult:
    nosology = row.get("nosology") or "normal"
    if nosology == "normal":
        return generate_record(parameters, config)
    if nosology == "av_block":
        n, m = map(int, row["ratio"].split(":"))
        return generate_av_block(parameters, config, ratio=(n, m))
    if nosology == "av_block_3":
        p_hr_bpm = int(row["p_hr_bpm"])
        if p_hr_bpm <= 0:
            raise ValueError("p_hr_bpm должен быть положительным")
        return generate_av_block_3(parameters, config, p_hr_bpm=p_hr_bpm)
    raise ValueError(f"Неизвестная нозология: {nosology}")


def reproduce_dataset(
    csv_path: Path,
    *,
    record_id: int | None = None,
    output_dir: Path | None = None,
    save_images: bool = False,
) -> Path:
    required_columns = {
        "record_id", "record_index", "sampler_seed", *CONFIG_COLUMNS,
        *(parameter.name for parameter in fields(SampledParameters)),
    }
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing_columns = required_columns.difference(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                "В CSV отсутствуют колонки: " + ", ".join(sorted(missing_columns)),
            )
        rows = [
            row for row in reader
            if record_id is None or int(row["record_index"]) == record_id
        ]
    if not rows:
        if record_id is not None:
            raise ValueError(f"Запись {record_id} не найдена в {csv_path}")
        raise ValueError("В CSV нет записей для воспроизведения")

    if output_dir is None:
        output_dir = csv_path.parent / "reproduced"
    if output_dir.resolve() == csv_path.parent.resolve():
        raise ValueError("Укажите выходную папку, отличную от папки исходного CSV")
    for row in rows:
        current_id = row["record_id"]
        required_values = required_columns.copy()
        if row.get("nosology") == "av_block":
            required_values.add("ratio")
        elif row.get("nosology") == "av_block_3":
            required_values.add("p_hr_bpm")
        missing_values = [
            name for name in sorted(required_values) if not row.get(name, "")
        ]
        if missing_values:
            raise ValueError(
                f"{current_id}: отсутствуют значения: " + ", ".join(missing_values),
            )
        if (output_dir / current_id).exists():
            raise FileExistsError(
                f"{output_dir / current_id} уже существует. "
                "Укажите другую --output-dir",
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        current_id = row["record_id"]
        try:
            parameters = parameters_from_row(row)
            config = config_from_row(row, parameters)
            result = generate_from_row(row, parameters, config)
            save_record(
                output_dir,
                config,
                result,
                parameters,
                sampler_seed=int(row["sampler_seed"]),
                record_index=int(row["record_index"]),
                save_image=save_images,
            )

        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"{current_id}: {exc}") from exc
        print(f"Воспроизведено: {output_dir / current_id}")
    return output_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Повторная генерация ЭКГ по сохранённым параметрам и seed из CSV",
    )
    parser.add_argument("csv_path", type=Path, help="Путь к исходному meta.csv")
    parser.add_argument(
        "--id", dest="record_id", type=int, metavar="N",
        help="Номер записи, например 1; без ID воспроизводятся все строки",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Папка результата; по умолчанию reproduced рядом с исходным CSV",
    )
    parser.add_argument(
        "--save-images", action="store_true",
        help="Сохранять signal.png вместе с signal.npy и metadata.json",
    )
    args = parser.parse_args(argv)
    try:
        output_dir = reproduce_dataset(
            args.csv_path,
            record_id=args.record_id,
            output_dir=args.output_dir,
            save_images=args.save_images,
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Результаты сохранены: {output_dir}")


if __name__ == "__main__":
    main()
