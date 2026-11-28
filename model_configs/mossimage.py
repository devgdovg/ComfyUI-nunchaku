"""
This module provides a wrapper for ComfyUI's MOSS-Image model configuration.

Note
----
Codes are adapted from:
 - https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/model_detection.py#model_config_from_unet
 - https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/supported_models.py#MOSSImage
 - https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/model_base.py#MOSSImage
"""

import torch
from comfy.model_base import MOSSImage
from comfy.supported_models import MOSSImage as MOSSImageModelConfig

from ..models.mossimage import patch_model


class NunchakuMOSSImage(MOSSImageModelConfig):
    """
    Nunchaku MOSS-Image model_config.
    """

    _DIT_CONFIG_ = {
        # This dict is the same as the result of execution of `comfy.model_detection#detect_unet_config` method for MOSS-Image
        'image_model': 'moss_image',
        'dim': 3072,
        'ffn_dim': 8192,
        'num_heads': 24,
        'num_layers': 42,
        'fused_qkv': True
    }


    def __init__(self, rank: int = 32, precision: str = "int4"):
        super().__init__(unet_config=self._DIT_CONFIG_)
        self.rank = rank
        self.precision = precision

    def get_model(self, state_dict: dict[str, torch.Tensor], prefix: str = "", device=None, **kwargs) -> MOSSImage:
        """
        Instantiate and return a Nunchaku optimized MOSSImage model_base object.

        Parameters
        ----------
        state_dict : dict
            Model state dictionary.
        prefix : str, optional
            Prefix for parameter names (default is "").
        device : torch.device or str, optional
            Device to load the model onto.
        **kwargs
            Additional keyword arguments for model initialization.

        Returns
        -------
        model_base.MOSSImage
            Instantiated model_base.MOSSImage object with Nunchaku quantized transformer blocks.
        """
        out: MOSSImage = super().get_model(state_dict, prefix, device)
        patch_model(out.diffusion_model, rank=self.rank, precision=self.precision, **kwargs)
        return out
