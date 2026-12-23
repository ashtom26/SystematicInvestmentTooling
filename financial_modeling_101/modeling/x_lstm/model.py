"""xLSTM backbone (official `xlstm` package, pure-PyTorch backends, CPU) in the shared sequence trainer.

The stack mixes mLSTM blocks (matrix memory, parallelizable) and sLSTM blocks (scalar memory
with recurrent memory mixing). The sLSTM uses the "vanilla" backend: the CUDA kernels are
not needed and do not run on this machine.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator
from xlstm import (
    FeedForwardConfig,
    mLSTMBlockConfig,
    mLSTMLayerConfig,
    sLSTMBlockConfig,
    sLSTMLayerConfig,
    xLSTMBlockStack,
    xLSTMBlockStackConfig,
)

from financial_modeling_101.modeling.sequence import SequenceModel, SequenceTrainingConfig


class XLSTMConfig(BaseModel):
    """Network size and block layout. Default: 2 blocks, mLSTM then sLSTM, width 32 (~20K parameters)."""

    model_config = ConfigDict(frozen=True)

    d_model: int = Field(32, ge=4)
    num_blocks: int = Field(2, ge=1)
    slstm_at: list[int] = Field(default_factory=lambda: [1])  # block indices that are sLSTM; others are mLSTM
    num_heads: int = Field(4, ge=1)
    conv1d_kernel_size: int = Field(4, ge=1)
    qkv_proj_blocksize: int = Field(4, ge=1)
    ff_proj_factor: float = Field(1.3, gt=0)  # feed-forward expansion after each sLSTM
    training: SequenceTrainingConfig = Field(default_factory=SequenceTrainingConfig)

    @model_validator(mode="after")
    def _check(self) -> XLSTMConfig:
        if self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if any(not 0 <= i < self.num_blocks for i in self.slstm_at):
            raise ValueError("slstm_at indices must be in [0, num_blocks)")
        return self


def build_xlstm(config: XLSTMConfig) -> xLSTMBlockStack:
    return xLSTMBlockStack(
        xLSTMBlockStackConfig(
            mlstm_block=mLSTMBlockConfig(
                mlstm=mLSTMLayerConfig(
                    conv1d_kernel_size=config.conv1d_kernel_size,
                    qkv_proj_blocksize=config.qkv_proj_blocksize,
                    num_heads=config.num_heads,
                )
            ),
            slstm_block=sLSTMBlockConfig(
                slstm=sLSTMLayerConfig(
                    backend="vanilla",
                    num_heads=config.num_heads,
                    conv1d_kernel_size=config.conv1d_kernel_size,
                    bias_init="powerlaw_blockdependent",
                ),
                feedforward=FeedForwardConfig(proj_factor=config.ff_proj_factor, act_fn="gelu"),
            ),
            context_length=config.training.lookback,
            num_blocks=config.num_blocks,
            embedding_dim=config.d_model,
            slstm_at=list(config.slstm_at),
        )
    )


class XLSTMModel(SequenceModel):
    def __init__(self, config: XLSTMConfig | None = None) -> None:
        self.config = config or XLSTMConfig()
        super().__init__(self.config.training, self.config.d_model, lambda: build_xlstm(self.config), "xlstm")
