# Borrowed from https://github.com/EvelynFan/FaceFormer/blob/main/main.py
import torch
import torch.nn as nn
import math


# Temporal Bias
def init_biased_mask(n_head, max_seq_len, period):
    def get_slopes(n):
        def get_slopes_power_of_2(n):
            start = (2**(-2**-(math.log2(n)-3)))
            ratio = start
            return [start*ratio**i for i in range(n)]
        if math.log2(n).is_integer():
            return get_slopes_power_of_2(n)                   
        else:                                                 
            closest_power_of_2 = 2**math.floor(math.log2(n)) 
            return get_slopes_power_of_2(closest_power_of_2) + get_slopes(2*closest_power_of_2)[0::2][:n-closest_power_of_2]
    slopes = torch.Tensor(get_slopes(n_head))
    bias = torch.div(torch.arange(start=0, end=max_seq_len, step=period).unsqueeze(1).repeat(1,period).view(-1), period, rounding_mode='floor')
    bias = - torch.flip(bias,dims=[0])
    alibi = torch.zeros(max_seq_len, max_seq_len)
    for i in range(max_seq_len):
        alibi[i, :i+1] = bias[-(i+1):]
    alibi = slopes.unsqueeze(1).unsqueeze(1) * alibi.unsqueeze(0)
    mask = (torch.triu(torch.ones(max_seq_len, max_seq_len)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    mask = mask.unsqueeze(0) + alibi
    return mask


# Alignment Bias  布尔矩阵
def enc_dec_mask(device, dataset, T, S, biwi_audio_pad=0, causal_audio=False, audio_frame_offset=0):
    """
    memory 中 True 表示该位置被屏蔽（不可 attend）。
    BIWI：wav2vec 时间维 S≈2T，原版每帧顶点仅可看 [i*2, i*2+2) 两个语音步；
    biwi_audio_pad>0 时在左右各扩展 pad 个语音步（并裁剪到 [0,S)）。
    causal_audio=True 时窗口只向左扩展 (hi 不跨过当前帧的语音步),
    即帧 i 只能看到 [i*2 - pad, i*2 + 2) — 过去 pad 个语音步 + 当前。
    VOCASET：wav2vec 已被插值到 30Hz，S=T，原版每帧顶点仅可看自身 [i, i+1)；
    biwi_audio_pad>0 时同样左右各扩展 pad 个语音步，window = 1+2*pad。
    audio_frame_offset>0 时表示 memory 是从该全局 motion 帧开始的局部音频窗口，
    用于 sliding-window streaming；pad=0 且 offset=0 时与原行为完全等价。
    """
    mask = torch.ones(T, S)
    if dataset == "BIWI":
        pad = int(biwi_audio_pad)
        audio_step_offset = int(audio_frame_offset) * 2
        for i in range(T):
            lo = i * 2 - pad - audio_step_offset
            hi = i * 2 + 2 if causal_audio else i * 2 + 2 + pad
            hi = hi - audio_step_offset
            lo_clip = max(0, lo)
            hi_clip = min(S, hi)
            if hi_clip > lo_clip:
                mask[i, lo_clip:hi_clip] = 0
            elif S > 0:
                # Keep old prefix rows finite when a local audio window starts
                # after their aligned audio. Only current/recent rows are used
                # for committed output, but fully-masked memory can create NaNs.
                idx = 0 if hi <= 0 else S - 1
                mask[i, idx] = 0
    elif dataset == "vocaset":
        pad = int(biwi_audio_pad)
        audio_step_offset = int(audio_frame_offset)
        for i in range(T):
            lo = i - pad - audio_step_offset
            hi = i + 1 if causal_audio else i + 1 + pad
            hi = hi - audio_step_offset
            lo_clip = max(0, lo)
            hi_clip = min(S, hi)
            if hi_clip > lo_clip:
                mask[i, lo_clip:hi_clip] = 0
            elif S > 0:
                idx = 0 if hi <= 0 else S - 1
                mask[i, idx] = 0
    return (mask==1).to(device=device)

# Periodic Positional Encoding
class PeriodicPositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, period=25, max_seq_len=600):
        super(PeriodicPositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(period, d_model)
        position = torch.arange(0, period, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # (1, period, d_model)
        repeat_num = (max_seq_len//period) + 1
        pe = pe.repeat(1, repeat_num, 1)
        self.register_buffer('pe', pe)
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
