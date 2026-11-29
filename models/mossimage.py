"""
This module patches the original MOSS-Image transformer model by injecting into Nunchaku optimized attention and feed forward submodules.

Note
----
The injected transformer model is `comfy.ldm.moss_image.model.MOSSImage` in ComfyUI repository
"""

import torch
import torch.nn as nn
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.ldm.moss_image.model import (
    Block,
    MOSSImage,
    TextBlock,
    TextEmbedder,
    gated_residual,
    modulated_rms_norm,
    situ,
)

from nunchaku.models.linear import SVDQW4A4Linear
from nunchaku.models.mossimage import MOSSImageW4A4FFNUpGateProject, MOSSImageW4A4OProject
from nunchaku.utils import pad_tensor

from .zimage import add_comfy_cast_weights_attr, fuse_to_svdquant_linear, fused_qkv_norm_rotary


class NunchakuMOSSImageTextBlock(nn.Module):
    def __init__(self, orig_block: TextBlock, **kwargs):
        super().__init__()
        self.comfy_attention = orig_block.comfy_attention
        self.num_heads = orig_block.num_heads
        self.norm1 = orig_block.norm1
        self.norm2 = orig_block.norm2
        self.q_norm = orig_block.q_norm
        self.k_norm = orig_block.k_norm
        self.qkv = SVDQW4A4Linear.from_linear(orig_block.qkv, **kwargs)
        add_comfy_cast_weights_attr(self.qkv, orig_block.qkv)
        self.proj = SVDQW4A4Linear.from_linear(orig_block.proj, **kwargs)
        add_comfy_cast_weights_attr(self.proj, orig_block.proj)
        self.ffn_up_gate = fuse_to_svdquant_linear(orig_block.ffn_up, orig_block.ffn_gate, **kwargs)
        self.ffn_down = SVDQW4A4Linear.from_linear(orig_block.ffn_down, **kwargs)
        add_comfy_cast_weights_attr(self.ffn_down, orig_block.ffn_down)

    def forward(self, x, pe, transformer_options={}, **kwargs):
        assert "packed_pe" in kwargs
        q, k, v = fused_qkv_norm_rotary(
            self.norm1(x),
            self.qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            kwargs["packed_pe"],
            rope_mode=1,
        ).chunk(3, dim=-1)
        q, k, v = (
            AttentionTensorContainer(q.flatten(2)),
            AttentionTensorContainer(k.flatten(2)),
            AttentionTensorContainer(v),
        )
        out = optimized_attention(
            q, k, v, self.num_heads, transformer_options=transformer_options, preferred_attention=self.comfy_attention
        )
        x = x + self.proj(out)
        y = self.norm2(x)
        up, gate = self.ffn_up_gate(y).chunk(2, dim=-1)
        return x + self.ffn_down(situ(up, gate))


def _patch_text_embedder(text_embedder: TextEmbedder, **kwargs):
    for idx, text_block in enumerate(text_embedder.blocks):
        text_embedder.blocks[idx] = NunchakuMOSSImageTextBlock(text_block, **kwargs)


class NunchakuMOSSImageBlock(nn.Module):
    def __init__(self, orig_block: Block, **kwargs):
        super().__init__()
        self.comfy_attention = orig_block.comfy_attention
        self.num_heads = orig_block.num_heads
        assert orig_block.fused_qkv
        self.fused_qkv = orig_block.fused_qkv
        self.norm1 = orig_block.norm1
        self.norm2 = orig_block.norm2
        self.q_norm = orig_block.q_norm
        self.k_norm = orig_block.k_norm
        self.proj = nn.ModuleDict(
            {
                "qkv": SVDQW4A4Linear.from_linear(orig_block.proj["qkv"], **kwargs),
                "o": MOSSImageW4A4OProject.from_linear(orig_block.proj["o"], **kwargs),
                "ffn_up_gate": MOSSImageW4A4FFNUpGateProject.from_linear(orig_block.proj["ffn_up_gate"], **kwargs),
                "ffn_down": SVDQW4A4Linear.from_linear(orig_block.proj["ffn_down"], **kwargs),
            }
        )

        add_comfy_cast_weights_attr(self.proj["qkv"], orig_block.proj["qkv"])
        add_comfy_cast_weights_attr(self.proj["o"], orig_block.proj["o"])
        add_comfy_cast_weights_attr(self.proj["ffn_up_gate"], orig_block.proj["ffn_up_gate"])
        add_comfy_cast_weights_attr(self.proj["ffn_down"], orig_block.proj["ffn_down"])

    def forward(self, x, mod, pe, transformer_options={}, **kwargs):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod  # shape of all these tensors: [batch, 1, 3072]
        y = modulated_rms_norm(x, self.norm1, scale_a, shift_a)
        assert "packed_pe" in kwargs
        q, k, v = fused_qkv_norm_rotary(
            y,
            self.proj["qkv"],
            self.q_norm.weight,
            self.k_norm.weight,
            kwargs["packed_pe"],
            rope_mode=1,
        ).chunk(3, dim=-1)
        q, k, v = (
            AttentionTensorContainer(q.flatten(2)),
            AttentionTensorContainer(k.flatten(2)),
            AttentionTensorContainer(v),
        )
        out = optimized_attention(
            q, k, v, self.num_heads, transformer_options=transformer_options, preferred_attention=self.comfy_attention
        )
        x = self.proj["o"](out, residual=x, gate=gate_a[0])  # fuse `o_proj` with `gated_residual`
        y = modulated_rms_norm(x, self.norm2, scale_f, shift_f)
        return gated_residual(x, self.proj["ffn_down"](self.proj["ffn_up_gate"](y)), gate_f)  # fused situ


def _patch_transformer_block(transformer: MOSSImage, **kwargs):
    for idx, block in enumerate(transformer.layers):
        transformer.layers[idx] = NunchakuMOSSImageBlock(block, **kwargs)


class MOSSImageRopeFuseBlockHook:
    """
    This class acts as a pre-forward hook on `NunchakuMOSSImageTextBlock` and `NunchakuMOSSImageBlock`,
    replace the `freqs_cis` tensor with packed one to align with the input format of `fused_qkv_norm_rotary` method.
    """

    def __init__(self):
        self.packed_pe_cache = {}
        self.hook_handles = []

    def pre_forward(
        self, module: NunchakuMOSSImageTextBlock | NunchakuMOSSImageBlock, input_args: tuple, input_kwargs: dict
    ):
        """
        Pre-forward hook method.
        Create a `packed_pe` tensor that is aligned with the input format of `fused_qkv_norm_rottary` method
        from the original `pe` and cache it in the  `packed_pe_cache` dict.
        """
        assert isinstance(module, (NunchakuMOSSImageTextBlock, NunchakuMOSSImageBlock))
        x: torch.Tensor = input_args[0]
        pe: torch.Tensor = input_args[1] if isinstance(module, NunchakuMOSSImageTextBlock) else input_args[2]
        if pe is None:
            return None
        cache_key = (pe.data_ptr(), pe.shape)
        packed_pe = self.packed_pe_cache.get(cache_key, None)
        if packed_pe is None:
            # pe shape example: torch.Size([1, 4160, 1, 64, 2, 2])
            pe = pe.squeeze(2)
            pe = pe.expand(x.shape[0], *pe.shape[1:]).flatten(0, 1).unsqueeze(0)  # [1, b*s, 64, 2, 2]
            sine = pe[..., 1, 0]
            cosine = pe[..., 0, 0]
            pe = torch.cat([sine, cosine], dim=-1)  # half-split layout
            packed_pe = pad_tensor(pe.contiguous(), 256, 1)
            self.packed_pe_cache[cache_key] = packed_pe
        input_kwargs["packed_pe"] = packed_pe
        return input_args, input_kwargs

    def hook(self, module: NunchakuMOSSImageTextBlock | NunchakuMOSSImageBlock):
        assert isinstance(module, (NunchakuMOSSImageTextBlock, NunchakuMOSSImageBlock))
        self.hook_handles.append(module.register_forward_pre_hook(self.pre_forward, with_kwargs=True))

    def unhook(self):
        for h in self.hook_handles:
            h.remove()
        self.hook_handles.clear()
        self.packed_pe_cache.clear()


class MOSSImageRopeFuseTransformerHook:
    """
    This class acts as a (both pre- and post- forward) hook on `comfy.ldm.moss_image.model.MOSSImage`,
    add hooks to its attention submodules for qkv/norm/RoPE fusion before forward pass,
    and remove the hooks added afterwards.
    """

    def pre_forward(self, module: MOSSImage, input_args: tuple):
        """
        Pre-forward hook method.
        Add a newly created `MOSSImageRopeFuseBlockHook` object to all the attention submodules in the `MOSSImage` model.
        """
        self.block_hook = MOSSImageRopeFuseBlockHook()
        for _, text_block in enumerate(module.text_embedder.blocks):
            self.block_hook.hook(text_block)
        for _, block in enumerate(module.layers):
            self.block_hook.hook(block)
        return None

    def post_forward(self, module: MOSSImage, input_args: tuple, output: tuple):
        """
        Post-forward hook method.
        Remove the hooks added by `pre_forward` method and clear the cached items.
        """
        self.block_hook.unhook()
        return None

    def hook(self, model: MOSSImage):
        assert isinstance(model, MOSSImage)
        self.pre_handle = model.register_forward_pre_hook(self.pre_forward)
        self.post_handle = model.register_forward_hook(self.post_forward, always_call=True)


def patch_model(diffusion_model: MOSSImage, **kwargs):
    """
    Patch the MOSSImage diffusion model by replacing the attention and feed forward modules with Nunchaku optimized ones in the transformer blocks.

    Parameters
    ----------
    diffusion_model : MOSSImage
        The MOSSImage diffusion model to be patched.
    """
    _patch_transformer_block(diffusion_model, **kwargs)
    _patch_text_embedder(diffusion_model.text_embedder, **kwargs)
    MOSSImageRopeFuseTransformerHook().hook(diffusion_model)
