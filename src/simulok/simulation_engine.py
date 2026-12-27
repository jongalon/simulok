"""Render and export one continuous, synchronized acoustic session."""

from collections import OrderedDict
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from os.path import relpath
from pathlib import Path
import shutil
import warnings

import numpy as np
import soundfile as sf

from simulok import __version__
from simulok.audio_preparation import resample_audio
from simulok.simulation import _load_prepared_samples, _validate_inputs


_EXTENSIONS = {"WAV": ".wav", "AIFF": ".aiff", "FLAC": ".flac"}
_RECORDING_FIELDS = (
    "recorder_id", "audio_path", "x_m", "y_m", "orientation_deg", "sample_rate",
    "n_samples", "duration_s", "ambient_reference_snr_db", "ambient_noise_rms_dbfs",
    "recording_rms_dbfs", "peak_before_encoding_dbfs", "peak_after_encoding_dbfs",
    "overrange_samples", "clipped_samples", "clipped_percentage",
)
_EVENT_FIELDS = (
    "source_id", "event_id", "species", "individual_id", "call_id",
    "x_m", "y_m", "start_time_s", "end_time_s", "duration_s",
)
_ARRIVAL_FIELDS = (
    "source_id", "event_id", "recorder_id", "distance_m", "propagation_factor",
    "propagation_delay_s", "arrival_time_theoretical_s", "arrival_sample_index",
    "arrival_time_effective_s", "received_fraction",
)
_CACHE_BYTES = 32 * 1024**2


def _event_row(source, event, call):
    x, y = event.position
    return {
        "source_id": source.source_id, "event_id": event.event_id,
        "species": source.species, "individual_id": source.individual_id,
        "call_id": call.call_id, "x_m": x, "y_m": y,
        "start_time_s": event.start_time_s, "end_time_s": event.start_time_s + call.duration_s,
        "duration_s": call.duration_s,
    }


def _call_samples(call, cache):
    # Reuse recent calls across events and recorders without retaining a large catalog.
    if call.call_id in cache:
        cache.move_to_end(call.call_id)
        return cache[call.call_id]
    samples = _load_prepared_samples(call)
    used = sum(audio.nbytes for audio in cache.values())
    if samples.nbytes <= _CACHE_BYTES:
        while used + samples.nbytes > _CACHE_BYTES:
            _, evicted = cache.popitem(last=False)
            used -= evicted.nbytes
        cache[call.call_id] = samples
    return samples


def _compose(scenario, schedule, recorder, rate, frames, arrivals, cache):
    signal = np.zeros(frames, dtype=np.float64)
    for source, event, call in schedule:
        propagation = scenario.propagation_model.calculate(event.position, recorder.position)
        delay = propagation["delay_s"]
        theoretical = event.start_time_s + delay
        index = round(theoretical * rate)
        samples = _call_samples(call, cache)
        count = min(len(samples), max(0, frames - index))
        if count:
            signal[index:index + count] += samples[:count].astype(np.float64) * propagation["gain"]
        arrivals.writerow({
            "source_id": source.source_id, "event_id": event.event_id,
            "recorder_id": recorder.recorder_id, "distance_m": propagation["distance_m"],
            "propagation_factor": propagation["gain"], "propagation_delay_s": delay,
            "arrival_time_theoretical_s": theoretical, "arrival_sample_index": index,
            "arrival_time_effective_s": index / rate, "received_fraction": count / len(samples),
        })
    return signal


def _dbfs(amplitude):
    return 20 * math.log10(amplitude) if amplitude else -math.inf


def _rng(seed, recorder_id, process):
    sequence = np.random.SeedSequence(seed, spawn_key=(process, *recorder_id.encode("utf-8")))
    return np.random.default_rng(sequence)


def _add_ambient(signal, scenario, config, recorder, catalog_target):
    environment = scenario.environment
    if not environment.enabled:
        return None, None
    snr = environment.reference_snr_db
    if environment.reference_snr_std_db:
        draw = _rng(scenario.seed, recorder.recorder_id, 0).standard_normal()
        snr += environment.reference_snr_std_db * draw
    try:
        target = 10.0 ** ((catalog_target - snr) / 20.0)
    except OverflowError as error:
        raise ValueError(f"{recorder.recorder_id}: ambient RMS is not representable") from error
    if not math.isfinite(target) or target <= 0:
        raise ValueError(f"{recorder.recorder_id}: ambient RMS is not representable")
    noise = _rng(config.seed, recorder.recorder_id, 1).standard_normal(len(signal))
    rms = math.sqrt(np.mean(np.square(noise)))
    if rms == 0:
        raise ValueError(f"{recorder.recorder_id}: cannot scale a zero-energy noise realization")
    noise /= rms
    noise *= target
    signal += noise
    # Scale before squaring to avoid overflow/underflow at extreme valid levels.
    actual = math.sqrt(np.mean(np.square(noise / target))) * target
    return snr, _dbfs(actual)


def _encode(path, signal, config, recorder_id):
    if not np.isfinite(signal).all():
        raise ValueError(f"{recorder_id}: rendered signal contains non-finite samples")
    peak = float(np.max(np.abs(signal)))
    overrange = int(np.count_nonzero(np.abs(signal) > 1))
    clipped = 0
    if config.output_subtype == "FLOAT":
        if peak > np.finfo(np.float32).max:
            raise ValueError(f"{recorder_id}: rendered signal exceeds the FLOAT representation")
        encoded = signal.astype(np.float32)
    else:
        bits = int(config.output_subtype.split("_")[1])
        scale = 1 << (bits - 1)
        # Round first, then count only values changed by integer saturation.
        codes = np.rint(np.clip(signal, -2, 2) * scale)
        clipped = int(np.count_nonzero((codes < -scale) | (codes > scale - 1)))
        codes = np.clip(codes, -scale, scale - 1)
        if bits == 16:
            encoded = codes.astype(np.int16)
        else:
            # SoundFile expects PCM_24 codes in the upper 24 bits of int32.
            encoded = (codes * (1 << (32 - bits))).astype(np.int32)
    if overrange or clipped:
        warnings.warn(
            f"{recorder_id}: {overrange} samples outside ±1, {clipped} samples clipped",
            RuntimeWarning, stacklevel=2,
        )
    sf.write(path, encoded, config.sample_rate, format=config.output_format,
             subtype=config.output_subtype)
    info = sf.info(path)
    if (info.frames, info.samplerate, info.channels, info.format, info.subtype) != (
        len(signal), config.sample_rate, 1, config.output_format, config.output_subtype,
    ):
        raise ValueError(f"{recorder_id}: encoded audio does not match its requested settings")
    peak_after = power_sum = 0.0
    for block in sf.blocks(path, blocksize=65_536, dtype="float64"):
        peak_after = max(peak_after, float(np.max(np.abs(block))))
        power_sum += float(np.dot(block, block))
    return {
        "recording_rms_dbfs": _dbfs(math.sqrt(power_sum / len(signal))),
        "peak_before_encoding_dbfs": _dbfs(peak),
        "peak_after_encoding_dbfs": _dbfs(peak_after),
        "overrange_samples": overrange, "clipped_samples": clipped,
        "clipped_percentage": 100 * clipped / len(signal),
    }


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def _catalog_reference(catalog_path, session_directory):
    try:
        reference = Path(relpath(catalog_path, start=session_directory))
    except ValueError:
        # Windows cannot make a relative path between different drives.
        reference = catalog_path
    return reference.as_posix()


class SimulationEngine:
    """Render one session per call to run, using a prepared catalog."""

    def run(self, scenario, catalog, config, output_dir):
        """Write one session at a new output directory and return its path."""
        directory = Path(output_dir)
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(f"Session output already exists: {directory}")
        directory = directory.resolve()
        schedule = _validate_inputs(scenario, catalog, config)
        if directory.is_relative_to(catalog.path):
            raise ValueError("Session output must be outside the prepared catalog")

        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir()  # Exclusive claim, including concurrent attempts.
        try:
            self._render(directory, scenario, catalog, config, schedule)
        except BaseException:
            shutil.rmtree(directory)
            raise
        return directory

    def _render(self, directory, scenario, catalog, config, schedule):
        rate = catalog.sample_rate
        output_rate = config.sample_rate
        count = config.n_output_samples
        frames = (count * rate + output_rate - 1) // output_rate
        (directory / "recordings").mkdir()
        _write_json(directory / "scenario.json", asdict(scenario))
        _write_json(directory / "simulation_config.json", asdict(config))
        with (directory / "events.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, _EVENT_FIELDS)
            writer.writeheader()
            writer.writerows(_event_row(*entry) for entry in schedule)

        cache = OrderedDict()
        with (
            (directory / "recordings.csv").open("w", encoding="utf-8", newline="") as file,
            (directory / "arrivals.csv").open("w", encoding="utf-8", newline="") as arrival_file,
        ):
            recordings = csv.DictWriter(file, _RECORDING_FIELDS)
            arrivals = csv.DictWriter(arrival_file, _ARRIVAL_FIELDS)
            recordings.writeheader()
            arrivals.writeheader()
            for recorder in scenario.recorders:
                signal = _compose(scenario, schedule, recorder, rate, frames, arrivals, cache)
                if rate != output_rate:
                    signal = resample_audio(signal, rate, output_rate)[:count].copy()
                if len(signal) != count:
                    raise ValueError("Resampling did not produce the required output length")
                snr, noise_rms = _add_ambient(
                    signal, scenario, config, recorder, catalog.target_rms_dbfs,
                )
                signal *= 10.0 ** (recorder.gain_db / 20.0)
                audio_path = Path("recordings") / (recorder.recorder_id + _EXTENSIONS[config.output_format])
                stats = _encode(directory / audio_path, signal, config, recorder.recorder_id)
                x, y = recorder.position
                recordings.writerow({
                    "recorder_id": recorder.recorder_id, "audio_path": audio_path.as_posix(),
                    "x_m": x, "y_m": y, "orientation_deg": recorder.orientation_deg,
                    "sample_rate": output_rate, "n_samples": count,
                    "duration_s": config.duration_actual_s, "ambient_reference_snr_db": snr,
                    "ambient_noise_rms_dbfs": noise_rms, **stats,
                })
                del signal

        _write_json(directory / ".session.json.tmp", {
            "session_id": directory.name, "simulok_version": __version__,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "call_catalog_path": _catalog_reference(catalog.path, directory),
            "catalog_sample_rate": rate,
            "catalog_target_rms_dbfs": catalog.target_rms_dbfs,
            "n_recorders": len(scenario.recorders), "n_sources": len(scenario.sources),
            "n_events": len(schedule), "n_samples_per_recording": count,
            "duration_actual_s": config.duration_actual_s,
        })
        (directory / ".session.json.tmp").rename(directory / "session.json")
