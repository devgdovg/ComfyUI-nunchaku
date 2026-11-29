"""
This module provides the :class:`NunchakuMOSSImageDiTLoader` class for loading Nunchaku MOSS-Image models.
"""

import json
import logging

import comfy.utils
import torch
from comfy import model_detection, model_management
from comfy.model_patcher import ModelPatcher

from nunchaku.models.transformers.utils import convert_fp16, patch_scale_key
from nunchaku.utils import check_hardware_compatibility, get_precision_from_quantization_config, is_turing

from ...model_configs.mossimage import NunchakuMOSSImage
from ..utils import get_filename_list, get_full_path_or_raise


def _load(sd: dict[str, torch.Tensor], metadata: dict[str, str] = {}):
    """
    Load a Nunchaku-quantized MOSS-Image diffusion model.

    Parameters
    ----------
    sd : dict[str, torch.Tensor]
        The state dictionary of the model.
    metadata : dict[str, str], optional
        Metadata containing quantization configuration (default is empty dict).

    Returns
    -------
    comfy.model_patcher.ModelPatcher
        The patched and loaded MOSS-Image model ready for inference.
    """
    quantization_config = json.loads(metadata.get("quantization_config", "{}"))
    precision = get_precision_from_quantization_config(quantization_config)
    rank = quantization_config.get("rank", 32)

    # Allow loading unets from checkpoint files
    diffusion_model_prefix = model_detection.unet_prefix_from_state_dict(sd)
    temp_sd = comfy.utils.state_dict_prefix_replace(sd, {diffusion_model_prefix: ""}, filter_keys=True)
    if len(temp_sd) > 0:
        sd = temp_sd

    load_device = model_management.get_torch_device()
    offload_device = model_management.unet_offload_device()
    check_hardware_compatibility(quantization_config, load_device)

    new_sd = sd

    model_config = NunchakuMOSSImage(rank=rank, precision=precision)

    if not is_turing():
        unet_dtype = torch.bfloat16
        manual_cast_dtype = None
        torch_dtype = torch.bfloat16
    else:
        unet_dtype = torch.bfloat16
        manual_cast_dtype = torch.float16
        torch_dtype = torch.float16
    logging.info(f"unet_dtype: {unet_dtype}, manual_cast_dtype: {manual_cast_dtype}, svdq_linear_dtype: {torch_dtype}")
    model_config.set_inference_dtype(unet_dtype, manual_cast_dtype)

    # patched_sd = _patch_state_dict(new_sd)
    model = model_config.get_model(new_sd, "", torch_dtype=torch_dtype)

    patch_scale_key(model.diffusion_model, new_sd)
    if torch_dtype == torch.float16:
        convert_fp16(model.diffusion_model, new_sd)

    model.load_model_weights(new_sd, "")
    return ModelPatcher(model, load_device=load_device, offload_device=offload_device)


class NunchakuMOSSImageDiTLoader:
    """
    Loader for Nunchaku MOSS-Image models.

    Attributes
    ----------
    RETURN_TYPES : tuple
        Output types for the node ("MODEL",).
    FUNCTION : str
        Name of the function to call ("load_model").
    CATEGORY : str
        Node category ("Nunchaku").
    TITLE : str
        Node title ("Nunchaku MOSS-Image DiT Loader").
    """

    @classmethod
    def INPUT_TYPES(s):
        """
        Define the input types and tooltips for the node.

        Returns
        -------
        dict
            A dictionary specifying the required inputs and their descriptions for the node interface.
        """
        return {
            "required": {
                "model_name": (
                    get_filename_list("diffusion_models"),
                    {"tooltip": "The Nunchaku MOSS-Image model."},
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_model"
    CATEGORY = "Nunchaku"
    TITLE = "Nunchaku MOSS-Image DiT Loader"

    def load_model(self, model_name: str, **kwargs):
        """
        Load the MOSS-Image model from file and return a patched model.

        Parameters
        ----------
        model_name : str
            The filename of the MOSS-Image model to load.

        Returns
        -------
        tuple
            A tuple containing the loaded and patched model.
        """
        model_path = get_full_path_or_raise("diffusion_models", model_name)
        sd, metadata = comfy.utils.load_torch_file(model_path, return_metadata=True)

        model = _load(sd, metadata=metadata)

        return (model,)
