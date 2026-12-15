"""Base expert architectures for the electricity-price prediction pool.

Each class carries a genome card used by the router and implements encode(v)
and head(h): encode maps a standardized input window to a hidden vector and
head maps that vector to the 24-step forecast.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .base import BaseExpert, OperatorGenomeCard


# Base experts

class DLinearExpert(BaseExpert):
    """M52: Linear decomposition - level/difference family."""
    genome_card = OperatorGenomeCard(
        model_id="M52", name="DLinear", family="linear",
        temporal_basis=["level", "difference"], spatial_basis=["identity"],
        robust_basis=["raw"], gate_basis=["static_gate"],
        spectral_affinity={"low_freq_decay": 0.7, "spike_heavy_tail": 0.3, "long_memory": 0.5, "strong_periodicity": 0.6},
        spatial_affinity={"static_low_rank": 0.8}, regime_affinity={"temporal_regime": 0.5}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.decomp = nn.AvgPool1d(kernel_size=3, stride=1, padding=1)
        self.trend_proj = nn.Linear(d_in, hidden)
        self.season_proj = nn.Linear(d_in, hidden)
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        # Decomposition
        v_u = v.unsqueeze(1)
        trend = self.decomp(v_u).squeeze(1)
        seasonal = v - trend
        h_t = self.trend_proj(trend)
        h_s = self.season_proj(seasonal)
        h = self.norm(h_t + h_s)
        return torch.relu(h)

    def head(self, h):
        return self._modules['head'](h)


class FITSExpert(BaseExpert):
    """M01: Frequency domain linear."""
    genome_card = OperatorGenomeCard(
        model_id="M01", name="FITS", family="frequency",
        temporal_basis=["fourier"], spatial_basis=["identity"],
        robust_basis=["raw"], gate_basis=["static_gate"],
        spectral_affinity={"low_freq_decay": 0.9, "spike_heavy_tail": 0.3, "long_memory": 0.4, "strong_periodicity": 0.9},
        spatial_affinity={"static_low_rank": 0.7}, regime_affinity={"temporal_regime": 0.6}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.freq_proj = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.enhance = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        hf = torch.fft.rfft(v, dim=1)
        hf[:, max(1, hf.shape[1] // 4):] = 0.0
        v_recon = torch.fft.irfft(hf, n=v.shape[1], dim=1)
        h = self.proj(v)
        h = self.norm(h)
        h_freq = self.freq_proj(v_recon)
        e = self.enhance(h_freq)
        return torch.relu(h_freq + e * 0.3 + h * 0.2)

    def head(self, h):
        return self._modules['head'](h)


class PatchTSTExpert(BaseExpert):
    """M50: Patch attention."""
    genome_card = OperatorGenomeCard(
        model_id="M50", name="PatchTST", family="attention",
        temporal_basis=["patch"], spatial_basis=["identity"],
        robust_basis=["layer_norm"], gate_basis=["input_dependent_gate"],
        spectral_affinity={"low_freq_decay": 0.6, "spike_heavy_tail": 0.5, "long_memory": 0.6, "strong_periodicity": 0.7},
        spatial_affinity={"static_low_rank": 0.6}, regime_affinity={"temporal_regime": 0.7}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, patch_len=16, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.patch_len = patch_len
        n_patches = max(1, d_in // patch_len)
        self.patch_embed = nn.Linear(patch_len, hidden)
        self.attn = nn.MultiheadAttention(hidden, 4, dropout=drop, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        B, D = v.shape
        # Patchify
        pad = (self.patch_len - D % self.patch_len) % self.patch_len
        v_pad = F.pad(v, (0, pad))
        patches = v_pad.view(B, -1, self.patch_len)
        h = self.patch_embed(patches)
        h, _ = self.attn(h, h, h, need_weights=False)
        h = h.mean(dim=1)
        return h

    def head(self, h):
        return self._modules['head'](h)


class MambaSSMExpert(BaseExpert):
    """M14: Selective SSM."""
    genome_card = OperatorGenomeCard(
        model_id="M14", name="MambaSSM", family="ssm",
        temporal_basis=["state_space"], spatial_basis=["identity"],
        robust_basis=["raw"], gate_basis=["static_gate"],
        spectral_affinity={"low_freq_decay": 0.7, "spike_heavy_tail": 0.5, "long_memory": 0.8, "strong_periodicity": 0.5},
        spatial_affinity={"static_low_rank": 0.5}, regime_affinity={"temporal_regime": 0.6}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.conv = nn.Conv1d(1, 1, kernel_size=5, padding=2)
        self.gate = nn.Linear(d_in, hidden)
        self.state = nn.Linear(d_in, hidden)
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        c = self.conv(v.unsqueeze(1)).squeeze(1)
        g = torch.sigmoid(self.gate(c))
        s = torch.tanh(self.state(c))
        h = self.norm(self.proj(c))
        return g * h + (1 - g) * s

    def head(self, h):
        return self._modules['head'](h)


class ModernTCNExpert(BaseExpert):
    """M17: Large-kernel CNN."""
    genome_card = OperatorGenomeCard(
        model_id="M17", name="ModernTCN", family="cnn",
        temporal_basis=["patch", "level"], spatial_basis=["identity"],
        robust_basis=["batch_norm"], gate_basis=["input_dependent_gate"],
        spectral_affinity={"low_freq_decay": 0.6, "spike_heavy_tail": 0.6, "long_memory": 0.5, "strong_periodicity": 0.8},
        spatial_affinity={"static_low_rank": 0.6}, regime_affinity={"temporal_regime": 0.7}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.conv1 = nn.Conv1d(1, 1, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(1, 1, kernel_size=3, padding=1)
        self.fusion = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(drop))
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        x_u = v.unsqueeze(1)
        c1 = self.conv1(x_u).squeeze(1)
        c2 = self.conv2(x_u).squeeze(1)
        h1 = self.norm(self.proj(c1))
        h2 = self.norm(self.proj(c2))
        h = self.fusion(torch.cat([h1, h2], dim=-1))
        return h

    def head(self, h):
        return self._modules['head'](h)


class AutoformerExpert(BaseExpert):
    """M47: Decomposition Autoformer."""
    genome_card = OperatorGenomeCard(
        model_id="M47", name="Autoformer", family="decomposition",
        temporal_basis=["fourier", "level"], spatial_basis=["identity"],
        robust_basis=["layer_norm"], gate_basis=["static_gate"],
        spectral_affinity={"low_freq_decay": 0.8, "spike_heavy_tail": 0.4, "long_memory": 0.6, "strong_periodicity": 0.9},
        spatial_affinity={"static_low_rank": 0.7}, regime_affinity={"temporal_regime": 0.7}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.decomp = nn.AvgPool1d(kernel_size=3, stride=1, padding=1)
        self.trend_proj = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.season_proj = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.fusion = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(drop))
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        x_u = v.unsqueeze(1)
        trend = self.decomp(x_u).squeeze(1)
        seasonal = v - trend
        h_t = self.trend_proj(trend)
        h_s = self.season_proj(seasonal)
        h_orig = self._preprocess(v)
        h = self.fusion(torch.cat([h_t, h_s], dim=-1))
        return h + h_orig * 0.3

    def _preprocess(self, x):
        return self.norm(self.proj(x))

    def head(self, h):
        return self._modules['head'](h)


class iTransformerExpert(BaseExpert):
    """M63: Variable attention (iTransformer)."""
    genome_card = OperatorGenomeCard(
        model_id="M63", name="iTransformer", family="attention",
        temporal_basis=["patch"], spatial_basis=["cross_section_attention"],
        robust_basis=["layer_norm"], gate_basis=["input_dependent_gate"],
        spectral_affinity={"low_freq_decay": 0.5, "spike_heavy_tail": 0.5, "long_memory": 0.7, "strong_periodicity": 0.6},
        spatial_affinity={"static_low_rank": 0.8, "cross_section_attention": 0.9}, regime_affinity={"temporal_regime": 0.6}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.attn = nn.MultiheadAttention(hidden, 4, dropout=drop, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Dropout(drop),
                                  nn.Linear(hidden * 2, hidden), nn.Dropout(drop))
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        h = self.proj(v).unsqueeze(1)  # (B, 1, H)
        h = self.norm(h)
        a, _ = self.attn(h, h, h, need_weights=False)
        h = h + a
        h = h + self.ffn(h)
        return h.squeeze(1)

    def head(self, h):
        return self._modules['head'](h)


class xLSTMExpert(BaseExpert):
    """M31: Extended LSTM / state tracking."""
    genome_card = OperatorGenomeCard(
        model_id="M31", name="xLSTM", family="ssm",
        temporal_basis=["state_space"], spatial_basis=["identity"],
        robust_basis=["raw"], gate_basis=["input_dependent_gate"],
        spectral_affinity={"low_freq_decay": 0.6, "spike_heavy_tail": 0.5, "long_memory": 0.9, "strong_periodicity": 0.4},
        spatial_affinity={"static_low_rank": 0.5}, regime_affinity={"temporal_regime": 0.6}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.mem = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.conv = nn.Conv1d(1, 1, kernel_size=3, padding=1)
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        c = self.conv(v.unsqueeze(1)).squeeze(1)
        h_c = self.norm(self.proj(c))
        h = self._preprocess(v)
        m = self.mem(h)
        g = self.gate(torch.cat([m, h_c], dim=-1))
        return h + m * 0.5 * g + h_c * (1 - g) * 0.3

    def _preprocess(self, x):
        return self.norm(self.proj(x))

    def head(self, h):
        return self._modules['head'](h)


class QuantMoExpert(BaseExpert):
    """M233: Moment, difference, and gating."""
    genome_card = OperatorGenomeCard(
        model_id="M233", name="QuantMo", family="hybrid",
        temporal_basis=["moment", "difference", "quantile"], spatial_basis=["identity"],
        robust_basis=["quantile"], gate_basis=["volatility_gate"],
        spectral_affinity={"low_freq_decay": 0.6, "spike_heavy_tail": 0.8, "long_memory": 0.6, "strong_periodicity": 0.7},
        spatial_affinity={"static_low_rank": 0.7}, regime_affinity={"temporal_regime": 0.8}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.moment_proj = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.diff_proj = nn.Sequential(nn.Linear(max(1, d_in - 1), hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        m = self.moment_proj(v)
        dv = v[:, 1:] - v[:, :-1] if v.size(1) > 1 else torch.zeros_like(v[:, :1])
        d = self.diff_proj(dv)
        g = self.gate(torch.cat([m, d], dim=-1))
        h = m * g + d * (1 - g)
        return self.norm(h)

    def head(self, h):
        return self._modules['head'](h)


class DRFNExpert(BaseExpert):
    """M89: Static-dynamic relation."""
    genome_card = OperatorGenomeCard(
        model_id="M89", name="DRFN", family="graph",
        temporal_basis=["level", "difference"], spatial_basis=["static_low_rank", "dynamic_coupling"],
        robust_basis=["layer_norm"], gate_basis=["input_dependent_gate"],
        spectral_affinity={"low_freq_decay": 0.7, "spike_heavy_tail": 0.5, "long_memory": 0.6, "strong_periodicity": 0.7},
        spatial_affinity={"static_low_rank": 0.9, "graph_coupling": 0.8}, regime_affinity={"spatial_regime": 0.7}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.static_proj = nn.Linear(d_in, hidden)
        self.dynamic_gate = nn.Sequential(nn.Linear(hidden, hidden), nn.Sigmoid())
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        h = self.proj(v)
        h = self.norm(h)
        s = self.static_proj(v)
        g = self.dynamic_gate(h)
        return g * h + (1 - g) * s

    def head(self, h):
        return self._modules['head'](h)


class TimeMixerExpert(BaseExpert):
    """M18: Multi-scale mixing."""
    genome_card = OperatorGenomeCard(
        model_id="M18", name="TimeMixer", family="decomposition",
        temporal_basis=["level", "difference", "moment"], spatial_basis=["identity"],
        robust_basis=["layer_norm"], gate_basis=["input_dependent_gate"],
        spectral_affinity={"low_freq_decay": 0.7, "spike_heavy_tail": 0.5, "long_memory": 0.6, "strong_periodicity": 0.8},
        spatial_affinity={"static_low_rank": 0.6}, regime_affinity={"temporal_regime": 0.7}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.coarse_gate = nn.Linear(d_in, hidden)
        self.fine_enhance = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.conv = nn.Conv1d(1, 1, kernel_size=3, padding=1)
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        h = self._preprocess(v)
        g = torch.sigmoid(self.coarse_gate(v))
        coarse = h * g
        fine = self.fine_enhance(h - h.mean(1, keepdim=True).expand_as(h))
        c = self.conv(v.unsqueeze(1)).squeeze(1)
        h_c = self.norm(self.proj(c))
        return coarse + fine * 0.4 + h * 0.2 + h_c * 0.2

    def _preprocess(self, x):
        return self.norm(self.proj(x))

    def head(self, h):
        return self._modules['head'](h)


class TFTExpert(BaseExpert):
    """M55: Quantile + variable selection."""
    genome_card = OperatorGenomeCard(
        model_id="M55", name="TFT", family="attention",
        temporal_basis=["quantile", "level"], spatial_basis=["exogenous_selection"],
        robust_basis=["quantile"], gate_basis=["volatility_gate"],
        spectral_affinity={"low_freq_decay": 0.6, "spike_heavy_tail": 0.7, "long_memory": 0.5, "strong_periodicity": 0.6},
        spatial_affinity={"exogenous_selection": 0.9}, regime_affinity={"temporal_regime": 0.7}, source="kept"
    )
    supports_quantile = True

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.var_sel = nn.Sequential(nn.Linear(d_in, hidden), nn.Sigmoid())
        self.context = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        sel = self.var_sel(v)
        h = self._preprocess(v)
        h = h * sel
        c = self.context(h.mean(1, keepdim=True).expand_as(h))
        return h + c * 0.3

    def _preprocess(self, x):
        return self.norm(self.proj(x))

    def head(self, h):
        return self._modules['head'](h)


class SilentAccumExpert(BaseExpert):
    """M220: Multi-scale conv + breakthrough (top hybrid)."""
    genome_card = OperatorGenomeCard(
        model_id="M220", name="SilentAccum", family="hybrid",
        temporal_basis=["patch", "difference", "moment"], spatial_basis=["identity"],
        robust_basis=["huber"], gate_basis=["spectral_gate"],
        spectral_affinity={"low_freq_decay": 0.7, "spike_heavy_tail": 0.7, "long_memory": 0.7, "strong_periodicity": 0.8},
        spatial_affinity={"static_low_rank": 0.7}, regime_affinity={"temporal_regime": 0.8}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.conv7 = nn.Conv1d(1, 1, kernel_size=7, padding=3)
        self.conv3 = nn.Conv1d(1, 1, kernel_size=3, padding=1)
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        c7 = self.conv7(v.unsqueeze(1)).squeeze(1)
        c3 = self.conv3(v.unsqueeze(1)).squeeze(1)
        h7 = self.norm(self.proj(c7))
        h3 = self.norm(self.proj(c3))
        g = self.gate(torch.cat([h7, h3], dim=-1))
        return h7 * g + h3 * (1 - g)

    def head(self, h):
        return self._modules['head'](h)


class RLinearExpert(BaseExpert):
    """M03: Residual Linear."""
    genome_card = OperatorGenomeCard(
        model_id="M03", name="RLinear", family="linear",
        temporal_basis=["level"], spatial_basis=["identity"],
        robust_basis=["raw"], gate_basis=["static_gate"],
        spectral_affinity={"low_freq_decay": 0.5, "spike_heavy_tail": 0.3, "long_memory": 0.4, "strong_periodicity": 0.4},
        spatial_affinity={"static_low_rank": 0.5}, regime_affinity={"temporal_regime": 0.5}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.res_block = nn.Sequential(
            nn.Linear(hidden, hidden * 2), nn.LayerNorm(hidden * 2), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden * 2, hidden)
        )
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        h = self._preprocess(v)
        return h

    def _preprocess(self, x):
        return self.norm(self.proj(x))

    def head(self, h):
        r = self.res_block(h)
        return self._modules['head'](h + r * 0.3)


class FreTSExpert(BaseExpert):
    """M117: Frequency MLP."""
    genome_card = OperatorGenomeCard(
        model_id="M117", name="FreTS", family="frequency",
        temporal_basis=["fourier"], spatial_basis=["identity"],
        robust_basis=["raw"], gate_basis=["static_gate"],
        spectral_affinity={"low_freq_decay": 0.9, "spike_heavy_tail": 0.3, "long_memory": 0.4, "strong_periodicity": 0.9},
        spatial_affinity={"static_low_rank": 0.6}, regime_affinity={"temporal_regime": 0.7}, source="kept"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.freq_mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        hf = torch.fft.rfft(v, dim=1)
        amp = hf.abs()
        k = max(1, amp.shape[1] // 4)
        _, idx = torch.topk(amp, k, dim=1)
        mask_fft = torch.zeros_like(amp)
        mask_fft.scatter_(1, idx, 1.0)
        v_freq = torch.fft.irfft(hf * mask_fft, n=v.shape[1], dim=1)
        h = self.freq_mlp(v_freq)
        return self.norm(h)

    def head(self, h):
        return self._modules['head'](h)


# Additional experts

class FlowStateMorphExpert(BaseExpert):
    """N01: SSM encoder + functional basis decoder."""
    genome_card = OperatorGenomeCard(
        model_id="N01", name="FlowStateMorph", family="ssm",
        temporal_basis=["state_space", "fourier"], spatial_basis=["identity"],
        robust_basis=["layer_norm"], gate_basis=["spectral_gate"],
        spectral_affinity={"low_freq_decay": 0.8, "spike_heavy_tail": 0.5, "long_memory": 0.9, "strong_periodicity": 0.6},
        spatial_affinity={"static_low_rank": 0.6}, regime_affinity={"temporal_regime": 0.7}, source="new"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, n_basis=32, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.n_basis = n_basis
        self.ssm = nn.LSTM(d_in, hidden, batch_first=True, num_layers=2, dropout=drop)
        self.basis_coef = nn.Linear(hidden, n_basis)
        self.head = nn.Linear(n_basis, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        v_seq = v.unsqueeze(1)  # (B, 1, D)
        h, _ = self.ssm(v_seq)
        h = h[:, -1, :]
        c = self.basis_coef(h)
        return c

    def head(self, h):
        return self._modules['head'](h)


class NBEATSxExpert(BaseExpert):
    """N07: Exogenous basis expansion."""
    genome_card = OperatorGenomeCard(
        model_id="N07", name="NBEATSx", family="basis_expansion",
        temporal_basis=["fourier", "level"], spatial_basis=["exogenous_selection"],
        robust_basis=["raw"], gate_basis=["static_gate"],
        spectral_affinity={"low_freq_decay": 0.8, "spike_heavy_tail": 0.4, "long_memory": 0.5, "strong_periodicity": 0.9},
        spatial_affinity={"exogenous_selection": 0.8}, regime_affinity={"temporal_regime": 0.7}, source="new"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.trend_basis = nn.Linear(d_in, hidden)
        self.season_basis = nn.Linear(d_in, hidden)
        self.exog_gate = nn.Sequential(nn.Linear(d_in, hidden), nn.Sigmoid())
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        t = self.trend_basis(v)
        s = self.season_basis(v)
        g = self.exog_gate(v)
        return self.norm(t * g + s * (1 - g))

    def head(self, h):
        return self._modules['head'](h)


class MSTLResidExpert(BaseExpert):
    """N10: MSTL + linear residual (statistical anchor)."""
    genome_card = OperatorGenomeCard(
        model_id="N10", name="MSTLResid", family="statistical",
        temporal_basis=["level", "difference"], spatial_basis=["identity"],
        robust_basis=["median"], gate_basis=["static_gate"],
        spectral_affinity={"low_freq_decay": 0.9, "spike_heavy_tail": 0.8, "long_memory": 0.3, "strong_periodicity": 0.9},
        spatial_affinity={"static_low_rank": 0.5}, regime_affinity={"temporal_regime": 0.5}, source="new"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        # Both projections follow the horizon argument; the map from the
        # hidden state is the one used by head().
        self.trend = nn.Linear(hidden, horizon)
        self.head = nn.Linear(d_in, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        return self.norm(self.proj(v))

    def head(self, h):
        # Use direct linear mapping from input (mimicking statistical model)
        return self.trend(h)


class CycleNetExpert(BaseExpert):
    """N08: Explicit periodic component."""
    genome_card = OperatorGenomeCard(
        model_id="N08", name="CycleNet", family="periodic",
        temporal_basis=["fourier", "level"], spatial_basis=["identity"],
        robust_basis=["raw"], gate_basis=["static_gate"],
        spectral_affinity={"low_freq_decay": 0.7, "spike_heavy_tail": 0.3, "long_memory": 0.4, "strong_periodicity": 1.0},
        spatial_affinity={"static_low_rank": 0.6}, regime_affinity={"temporal_regime": 0.8}, source="new"
    )

    def __init__(self, d_in, hidden=256, drop=0.1, horizon=24):
        super().__init__(d_in, hidden, drop)
        self.period_embed = nn.Linear(d_in, hidden)
        self.head = nn.Linear(hidden, horizon)

    def encode(self, v, mask=None):
        if mask is not None:
            v = v * mask
        h = self.proj(v)
        h = self.norm(h)
        p = torch.sin(h * 0.15) * 0.2
        return torch.relu(h + p)

    def head(self, h):
        return self._modules['head'](h)


# ============== Registry ==============

EXPERT_REGISTRY = {
    "M01": FITSExpert,
    "M03": RLinearExpert,
    "M14": MambaSSMExpert,
    "M17": ModernTCNExpert,
    "M18": TimeMixerExpert,
    "M31": xLSTMExpert,
    "M47": AutoformerExpert,
    "M50": PatchTSTExpert,
    "M52": DLinearExpert,
    "M55": TFTExpert,
    "M63": iTransformerExpert,
    "M89": DRFNExpert,
    "M117": FreTSExpert,
    "M220": SilentAccumExpert,
    "M233": QuantMoExpert,
    "N01": FlowStateMorphExpert,
    "N07": NBEATSxExpert,
    "N08": CycleNetExpert,
    "N10": MSTLResidExpert,
}


def get_expert(model_id: str, d_in: int, hidden: int = 256, drop: float = 0.1,
               horizon: int = 24):
    """Instantiate an expert by model_id with the given width, dropout, and horizon."""
    if model_id not in EXPERT_REGISTRY:
        raise ValueError(f"Unknown model_id: {model_id}. Available: {list(EXPERT_REGISTRY.keys())}")
    return EXPERT_REGISTRY[model_id](d_in, hidden, drop, horizon=horizon)


def get_all_cards() -> dict:
    """Return all genome cards."""
    cards = {}
    for mid, cls in EXPERT_REGISTRY.items():
        if cls.genome_card is not None:
            cards[mid] = cls.genome_card
    return cards
