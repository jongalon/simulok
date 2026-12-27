"""Configuration for the stationary acoustic background."""

from dataclasses import dataclass, field

from simulok._validation import finite_real


@dataclass(frozen=True)
class Environment:
    """White Gaussian ambient noise with a catalog-referenced SNR in dB."""

    enabled: bool = True
    reference_snr_db: float = 30.0
    reference_snr_std_db: float = 0.0
    noise_model: str = field(default="white_gaussian", init=False)

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise TypeError("enabled must be a boolean")
        snr = finite_real("reference_snr_db", self.reference_snr_db)
        spread = finite_real("reference_snr_std_db", self.reference_snr_std_db)
        if spread < 0:
            raise ValueError("reference_snr_std_db must be nonnegative")
        object.__setattr__(self, "reference_snr_db", snr)
        object.__setattr__(self, "reference_snr_std_db", spread)
