from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple


import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from nemo.core.classes.exportable import Exportable
from nemo.core.classes.mixins import AccessMixin
from nemo.core.classes.module import NeuralModule

__all__ = ['WhisperEncoder']

try:
    from torch.nn.functional import scaled_dot_product_attention

    SDPA_AVAILABLE = True
except (ImportError, RuntimeError, OSError):
    scaled_dot_product_attention = None
    SDPA_AVAILABLE = False


@dataclass
class ModelDimensions:
    n_mels: int
    n_audio_ctx: int
    n_audio_state: int
    n_audio_head: int
    n_audio_layer: int
    n_langs: int

class LayerNorm(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.float()).type(x.dtype)


class Linear(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        return F.linear(
            x,
            self.weight.to(x.dtype),
            None if self.bias is None else self.bias.to(x.dtype),
        )


class Conv1d(nn.Conv1d):
    def _conv_forward(
        self, x: Tensor, weight: Tensor, bias: Optional[Tensor]
    ) -> Tensor:
        return super()._conv_forward(
            x, weight.to(x.dtype), None if bias is None else bias.to(x.dtype)
        )


def sinusoids(length, channels, max_timescale=10000):
    """Returns sinusoids for positional embedding"""
    assert channels % 2 == 0
    log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
    scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


@contextmanager
def disable_sdpa():
    prev_state = MultiHeadAttention.use_sdpa
    try:
        MultiHeadAttention.use_sdpa = False
        yield
    finally:
        MultiHeadAttention.use_sdpa = prev_state


class MultiHeadAttention(nn.Module):
    use_sdpa = True

    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.query = Linear(n_state, n_state)
        self.key = Linear(n_state, n_state, bias=False)
        self.value = Linear(n_state, n_state)
        self.out = Linear(n_state, n_state)

    def forward(
        self,
        x: Tensor,
        xa: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        kv_cache: Optional[dict] = None,
    ):
        q = self.query(x)

        if kv_cache is None or xa is None or self.key not in kv_cache:
            # hooks, if installed (i.e. kv_cache is not None), will prepend the cached kv tensors;
            # otherwise, perform key/value projections for self- or cross-attention as usual.
            k = self.key(x if xa is None else xa)
            v = self.value(x if xa is None else xa)
        else:
            # for cross-attention, calculate keys and values once and reuse in subsequent calls.
            k = kv_cache[self.key]
            v = kv_cache[self.value]

        wv, qk = self.qkv_attention(q, k, v, mask)
        return self.out(wv), qk

    def qkv_attention(
        self, q: Tensor, k: Tensor, v: Tensor, mask: Optional[Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        n_batch, n_ctx, n_state = q.shape
        scale = (n_state // self.n_head) ** -0.25
        q = q.view(*q.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)
        k = k.view(*k.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)
        v = v.view(*v.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)

        if SDPA_AVAILABLE and MultiHeadAttention.use_sdpa:
            # Convert boolean mask to additive float mask for SDPA
            # mask shape: (batch, 1, seq_len, seq_len) with True = positions to mask
            attn_mask = None
            if mask is not None:
                attn_mask = torch.zeros(mask.shape, dtype=q.dtype, device=q.device)
                attn_mask.masked_fill_(mask, float('-inf'))
            
            # SDPA handles scaling internally with scale=1/sqrt(d_head)
            a = scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            out = a.permute(0, 2, 1, 3).flatten(start_dim=2)
            qk = None
        else:
            qk = (q * scale) @ (k * scale).transpose(-1, -2)
            if mask is not None:
                qk = qk.masked_fill(mask, -10000.0)
                qk = qk.float()
                w = F.softmax(qk, dim=-1).to(q.dtype).masked_fill(mask, 0.0)
            else:
                qk = qk.float()
                w = F.softmax(qk, dim=-1).to(q.dtype)
            out = (w @ v).permute(0, 2, 1, 3).flatten(start_dim=2)
            qk = qk.detach()

        return out, qk
    
class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int, cross_attention: bool = False):
        super().__init__()

        self.attn = MultiHeadAttention(n_state, n_head)
        self.attn_ln = LayerNorm(n_state)

        self.cross_attn = (
            MultiHeadAttention(n_state, n_head) if cross_attention else None
        )
        self.cross_attn_ln = LayerNorm(n_state) if cross_attention else None

        n_mlp = n_state * 4
        self.mlp = nn.Sequential(
            Linear(n_state, n_mlp), nn.GELU(), Linear(n_mlp, n_state)
        )
        self.mlp_ln = LayerNorm(n_state)

    def forward(
        self,
        x: Tensor,
        xa: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        kv_cache: Optional[dict] = None,
    ):
        x = x + self.attn(self.attn_ln(x), mask=mask, kv_cache=kv_cache)[0]
        if self.cross_attn:
            x = x + self.cross_attn(self.cross_attn_ln(x), xa, kv_cache=kv_cache)[0]
        x = x + self.mlp(self.mlp_ln(x))
        return x

def get_conv1d_output_dim(
    input_dim: torch.Tensor,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
) -> torch.Tensor:
    """
    This function calculates torch.nn.Conv1d output dimension

    Parameters
    ----------
    input_dim : `torch.Tensor`, required.
        Input dimensions or lengths of shape `(batch)`
    kernel_size : `int`, required
        Size of the convolving kernel
    stride : `int`, required
        Stride of the convolution
    padding : `int`, required
        Padding added to both sides of the input
    dilation : `int`, required
        Spacing between kernel elements

    Returns
    -------
    torch.Tensor
        output dimensions or lengths of shape `(batch)` and dtype `torch.int32`
    """
    output_dim = (
        torch.floor((input_dim + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
    )
    return output_dim.to(dtype=torch.int32)

def calculate_sequence_lengths(
    signal_lengths: torch.Tensor,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
) -> torch.Tensor:
    """
    This function calculates torch.nn.Conv1d output dimension for given n number of signal_lengths

    Parameters
    ----------
    signal_lengths : `torch.Tensor`, required.
        Input sequence lengths of shape `(batch)`
    kernel_size : `int`, required
        Size of the convolving kernel
    stride : `int`, required
        Stride of the convolution
    padding : `int`, required
        Padding added to both sides of the input
    dilation : `int`, required
        Spacing between kernel elements

    Returns
    -------
    output sequence lengths of shape `(batch)` and dtype `torch.int32`

    """
    output_lengths = get_conv1d_output_dim(
        signal_lengths,
        kernel_size,
        stride,
        padding,
        dilation,
    )

    return output_lengths

def calculate_padding_mask(lengths: torch.Tensor) -> torch.Tensor:
    """
    Calculate padding mask for the given lengths.

    Parameters
    ----------
    lengths: ``torch.Tensor``
        Input lengths tensor of shape (batch,)

    Returns
    -------
    padding_mask: ``torch.Tensor``
        Padding mask of shape (batch, seq_len)

    Example
    -------
    >>> lengths = torch.Tensor([2, 3])
    >>> padding_mask = calculate_padding_mask(lengths)
    >>> padding_mask
    tensor(
        [[False, False,  True],
        [False, False, False]]
    )
    """
    max_length = int(torch.max(lengths).item())
    padding_mask = torch.arange(max_length, device=lengths.device)[None, :] >= lengths[:, None]

    return padding_mask


def calculate_attention_mask(lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate padding mask and attention masks for the given lengths.

    To understand the difference b/w attention mask and padding mask,
    checkout the following: https://stackoverflow.com/q/62629644

    Parameters
    ----------
    lengths: ``torch.Tensor``
        Input lengths tensor of shape (batch, )

    Returns
    -------
    padding_mask: ``torch.Tensor``
        Padding mask of shape (batch, seq_len)
    self_attn_mask: ``torch.Tensor``
        Attention mask of shape (batch, seq_len, seq_len)

    Example
    -------
    >>> lengths = torch.Tensor([2, 3])
    >>> pad_mask, attn_mask = calculate_attention_mask(lengths)
    >>> pad_mask
    tensor(
        [[False, False,  True],
        [False, False, False]]
    )
    >>> attn_mask
    tensor([
        [[False, False,  True],
        [False, False,  True],
        [ True,  True,  True]],

        [[False, False, False],
        [False, False, False],
        [False, False, False]]
    ])
    """
    padding_mask: torch.Tensor = calculate_padding_mask(lengths)
    self_attn_mask: torch.Tensor = padding_mask.unsqueeze(1) | padding_mask.unsqueeze(2)

    return padding_mask, self_attn_mask

class AudioEncoder(nn.Module):
    def __init__(
        self, n_mels: int, n_ctx: int, n_state: int, n_head: int, n_layer: int
    ):
        super().__init__()
        self.conv1 = Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state))

        self.blocks: Iterable[ResidualAttentionBlock] = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)]
        )
        self.ln_post = LayerNorm(n_state)
        # self.logmel_spectrogram = log_mel_spectrogram

    def forward(self, x: Tensor, mask):
        """
        x : torch.Tensor, shape = (batch_size, n_mels, n_ctx)
            the mel spectrogram of the audio
        """

        x = F.gelu(self.conv1(x)) # (b, mel, t/2)
        x = F.gelu(self.conv2(x)) # (b, mel, t/4)
        x = x.permute(0, 2, 1) # (b, t/4, mel)

        # assert x.shape[1:] == self.positional_embedding.shape, "incorrect audio shape"
        x = (x + self.positional_embedding[:x.shape[1]]).to(x.dtype)

        for block in self.blocks:
            x = block(x, mask=mask)

        x = self.ln_post(x)
        return x
    
    def calculate_susbsampling_output_size(self, signal_lengths: torch.Tensor) -> torch.Tensor:
        """
        Calculates the output size of a Whisper convolutional layers

        Parameters
        ----------
        signal_lengths: ``torch.Tensor``
            Length of each audio signal in the batch (1D tensor) of shape (batch, )
        """
        signal_lengths = calculate_sequence_lengths(
            signal_lengths,
            kernel_size=self.conv1.kernel_size[0],
            stride=self.conv1.stride[0],
            padding=int(self.conv1.padding[0]),
            dilation=self.conv1.dilation[0],
        )
        signal_lengths = calculate_sequence_lengths(
            signal_lengths,
            kernel_size=self.conv2.kernel_size[0],
            stride=self.conv2.stride[0],
            padding=int(self.conv2.padding[0]),
            dilation=self.conv2.dilation[0],
        )

        return signal_lengths



class WhisperEncoder(NeuralModule, AccessMixin, Exportable):
    def __init__(self, model_dims: ModelDimensions):
        super().__init__()
        self.model_dims = model_dims
        self.encoder = AudioEncoder(
            n_mels=model_dims.n_mels,
            n_ctx=model_dims.n_audio_ctx,
            n_state=model_dims.n_audio_state,
            n_head=model_dims.n_audio_head,
            n_layer=model_dims.n_audio_layer,
        )

    def forward(self, audios: Tensor, length: Optional[Tensor] = None):
        """
        audios : torch.Tensor, shape = (batch_size, n_mels, n_ctx)
            the mel spectrogram of the audio
        length : Optional[torch.Tensor], shape = (batch_size,)
            the valid lengths of each mel spectrogram in the batch
        """
        signal_lengths = self.encoder.calculate_susbsampling_output_size(length)
        _, attn_mask = calculate_attention_mask(signal_lengths)

        encoder_output = self.encoder(audios, mask=attn_mask.unsqueeze(1))
        return encoder_output, signal_lengths