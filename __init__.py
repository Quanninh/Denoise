"""DuoFilter V5 Modular Implementation."""

from .model.ERBFilterBank import ERBFilterBank, wav_to_stft, stft_to_wav
from .model.EMANorm import CausalEmaNorm
from .model.Layer import (
    get_groups,
    CustomLayerNorm,
    LayerScale,
    CausalDepthwiseConv2d,
    CausalDepthwiseConvTranspose2d,
    PConv2d,
)
from .model.DuoFilter import (
    CausalSeparableConv2d,
    CausalSeparableConvTranspose2d,
    ADCB,
    CausalConvGLU,
    ADCB_Temporal_Block,
    ADCB_Temporal_Bottleneck,
    DuoFilter,
    build_optimizer_param_groups,
)
from .loss.loss import MultiResolutionNormLoss
from .data.dataset_generator import DynamicMixingDataset
from .data.data_loader import get_dataloaders, VirtualEpochSampler
from .engine.train import train_model
from .engine.evaluate import evaluate_model
from .eval_voicebank import (
    calculate_si_sdr,
    calculate_stoi,
    calculate_pesq,
    print_model_complexity,
    evaluate_vctk_demand,
    main as run_voicebank_eval,
)

__all__ = [
    "ERBFilterBank",
    "wav_to_stft",
    "stft_to_wav",
    "CausalEmaNorm",
    "get_groups",
    "CustomLayerNorm",
    "LayerScale",
    "CausalDepthwiseConv2d",
    "CausalDepthwiseConvTranspose2d",
    "PConv2d",
    "CausalSeparableConv2d",
    "CausalSeparableConvTranspose2d",
    "ADCB",
    "CausalConvGLU",
    "ADCB_Temporal_Block",
    "ADCB_Temporal_Bottleneck",
    "DuoFilter",
    "build_optimizer_param_groups",
    "MultiResolutionNormLoss",
    "DynamicMixingDataset",
    "VirtualEpochSampler",
    "get_dataloaders",
    "train_model",
    "evaluate_model",
    "calculate_si_sdr",
    "calculate_stoi",
    "calculate_pesq",
    "print_model_complexity",
    "evaluate_vctk_demand",
    "run_voicebank_eval",
]
