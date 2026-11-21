import shutil

import numpy as np
import soundfile as sf

from simulok.call import Call
from simulok.call_catalog import CallCatalog


def test_prepared_catalog_loads_without_original(tmp_path):
    source_wav = tmp_path / "source.wav"
    sf.write(
        source_wav,
        np.full(8000, 0.1),
        8000,
        subtype="FLOAT",
    )

    original = CallCatalog("original", tmp_path / "original")
    original.add_call(
        Call(
            "call_001",
            source_wav,
            species="Parus major",
            individual_id="bird_001",
        )
    )
    original.finalize()

    prepared = CallCatalog(
        "prepared",
        tmp_path / "prepared",
        catalog_type="prepared",
        source_catalog={
            "catalog_id": "original",
            "relative_path": "../original",
        },
        preparation_config={"sample_rate": 8000},
    )

    prepared.add_call(
        Call(
            "call_001",
            source_wav,
            species="Parus major",
            individual_id="bird_001",
        )
    )
    prepared.finalize()

    # Simulate the removal of the original catalog.
    shutil.rmtree(original.catalog_path)

    # The prepared catalog must remain independently usable.
    loaded = CallCatalog.load(prepared.catalog_path)
    loaded.validate()

    audio, sample_rate = loaded.get_call("call_001").load_audio()

    assert sample_rate == 8000
    assert audio.ndim == 1
    assert loaded.catalog_type == "prepared"
    assert loaded.source_catalog["catalog_id"] == "original"