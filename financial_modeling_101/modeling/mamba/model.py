"""Mamba backbone (`mambapy`, pure PyTorch with a parallel scan, CPU) in the shared sequence trainer."""

from __future__ import annotations

from mambapy.mamba import Mamba, MambaConfig
from pydantic import BaseModel, ConfigDict, Field

from financial_modeling_101.modeling.sequence import SequenceModel, SequenceTrainingConfig


class MambaModelConfig(BaseModel):
    """Network size. Default: 2 Mamba blocks, width 32, state size 16 (~20K parameters)."""

    model_config = ConfigDict(frozen=True)

    d_model: int = Field(32, ge=4)  # D, channels
    n_layers: int = Field(2, ge=1)
    d_state: int = Field(16, ge=1)  # N, SSM state per channel
    expand_factor: int = Field(2, ge=1)  # E, inner width E*D
    d_conv: int = Field(4, ge=1)  # short causal convolution before the SSM
    training: SequenceTrainingConfig = Field(default_factory=SequenceTrainingConfig)


def build_mamba(config: MambaModelConfig) -> Mamba:
    return Mamba(
        MambaConfig(
            d_model=config.d_model,
            n_layers=config.n_layers,
            d_state=config.d_state,
            expand_factor=config.expand_factor,
            d_conv=config.d_conv,
            pscan=True,
        )
    )


class MambaModel(SequenceModel):
    def __init__(self, config: MambaModelConfig | None = None) -> None:
        self.config = config or MambaModelConfig()
        super().__init__(self.config.training, self.config.d_model, lambda: build_mamba(self.config), "mamba")
