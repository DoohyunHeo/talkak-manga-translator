"""Hayai 한 토큰 계산 중 크기가 바뀌지 않는 연산만 CUDA 그래프로 재생한다.

토큰 선택, 종료, 캐시 할당은 기존 모델이 맡는다. 패딩 없이 실제 길이로
어텐션을 계산하기 위해 그 앞과 뒤만 따로 녹화한다.
"""
import logging
from threading import Lock

import torch
from torch.nn import functional as F

logger = logging.getLogger(__name__)


class _ReplayUnavailable(Exception):
    """기존 생성기로 처음부터 다시 읽어 진행 중이던 KV 캐시를 버린다."""


class _TokenLayer(torch.nn.Module):
    """길이가 변하는 어텐션 앞뒤의 두 그래프."""

    def __init__(self, layer, rotary):
        super().__init__()
        self.layer = layer
        self.rotary = rotary
        self.graphs = None

    @property
    def attn(self):
        # 생성기가 각 층의 캐시를 만들 때 참조한다.
        return self.layer.attn

    def _before(self):
        a = self.attn
        h = self.layer.attn_norm(self.x)
        batch = len(self.x)
        q = a.w_q(h).view(batch, 1, a.h_q, a.d_head)
        k = a.w_k(h).view(batch, 1, a.h_kv, a.d_head)
        v = a.w_v(h).view(batch, 1, a.h_kv, a.d_head)
        q, k = a.q_norm(q), a.k_norm(k)
        q = self.rotary(q, self.cos, self.sin)
        k = self.rotary(k, self.cos, self.sin)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def _after(self):
        context = self.context.transpose(1, 2).contiguous().view(len(self.x), 1, -1)
        h = self.x + self.layer.attn_res_scale * self.attn.w_o(context)
        return h + self.layer.ffn_res_scale * self.layer.ffn(self.layer.ffn_norm(h))

    def _capture(self, x, cos, sin):
        self.x = x.clone()
        self.cos = cos.contiguous().clone()
        self.sin = sin.contiguous().clone()
        self.context = x.new_zeros((len(x), self.attn.h_q, 1, self.attn.d_head))
        stream = torch.cuda.Stream(device=x.device)
        current = torch.cuda.current_stream(x.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            self._before()
            self._after()
        current.wait_stream(stream)
        pre, post = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(pre, stream=stream):
            self.qkv = self._before()
        with torch.cuda.graph(post, stream=stream):
            self.output = self._after()
        self.graphs = pre, post

    def forward(self, x, mask=None, cos_sin=None, kv_cache=None, layer_idx=None, cache_seqlens=0):
        if (x.shape[:2] != (16, 1) or mask is not None or cos_sin is None or kv_cache is None
                or not x.is_cuda or x.dtype != torch.float16 or self.layer.training
                or not torch.is_autocast_enabled() or torch.get_autocast_dtype("cuda") != torch.float16):
            return self.layer(x, mask=mask, cos_sin=cos_sin, kv_cache=kv_cache,
                              layer_idx=layer_idx, cache_seqlens=cache_seqlens)
        try:
            return self._step(x, cos_sin, kv_cache[layer_idx], cache_seqlens)
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, TypeError, AttributeError) as exc:
            if (type(exc).__name__ == "AcceleratorError" or "cuda error" in str(exc).lower()
                    or "device-side assert" in str(exc).lower()):
                raise
            raise _ReplayUnavailable from exc

    def _step(self, x, cos_sin, cache, cache_seqlens):
        cos, sin = cos_sin
        if self.graphs is None:
            self._capture(x, cos, sin)
        else:
            for dst, src in ((self.x, x), (self.cos, cos), (self.sin, sin)):
                if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
                    raise _ReplayUnavailable
                dst.copy_(src)

        pre, post = self.graphs
        pre.replay()
        q, k, v = self.qkv
        keys, values = cache
        end = cache_seqlens + 1
        keys[:, :, cache_seqlens:end] = k
        values[:, :, cache_seqlens:end] = v
        # 남은 캐시를 마스크로 가리지 말고, 원래처럼 지금까지 쓴 부분만 넘긴다.
        # The occupied prefixes still have unit stride along the head dimension.
        # Pass their actual length without copying the entire history each step.
        ctx = F.scaled_dot_product_attention(
            q, keys[:, :, :end], values[:, :, :end],
            attn_mask=None, dropout_p=0.0, is_causal=False, enable_gqa=True,
        )
        if ctx.dtype != self.context.dtype or ctx.shape != self.context.shape:
            raise _ReplayUnavailable
        self.context.copy_(ctx)
        post.replay()
        return self.output


class HayaiSteps:
    """판독기마다 모델·스트림 한 쌍에만 재사용한다. 작은 묶음은 원판을 쓴다."""

    def __init__(self):
        self.lock = Lock()
        self.layers = None
        self.disabled = not (hasattr(torch, "get_autocast_dtype")
                             and hasattr(getattr(torch, "compiler", None), "is_compiling"))

    def _prepare(self, model, device):
        layers = model.decoder.layers
        if self.layers is not None and self.original is not layers:
            self.layers = self.original = None
        if self.layers is None:
            rotary = type(layers[0].attn).forward.__globals__["apply_rotary_emb_2d"]
            if any(type(a).__name__ != "DecoderLayer" or a.attn.h_kv == a.attn.h_q for a in layers):
                raise _ReplayUnavailable
            self.layers = torch.nn.ModuleList(_TokenLayer(layer, rotary) for layer in layers)
            self.stream = torch.cuda.current_stream(device)
            self.original = layers
            self.weights = tuple(p.data_ptr() for p in layers.parameters())
        return (layers is self.original and len(layers) == len(self.layers)
                and self.stream == torch.cuda.current_stream(device)
                and all(a is b.layer for a, b in zip(layers, self.layers, strict=True))
                and self.weights == tuple(p.data_ptr() for p in layers.parameters()))

    def generate(self, model, **options):
        # 같은 판독기의 두 호출이 버퍼를 함께 쓰지 않도록 하고 층 목록은 반드시 되돌린다.
        pixels = options["pixel_values"]
        with self.lock:
            if (self.disabled or not pixels.is_cuda or pixels.shape[0] != 16 or model.training
                    or not torch.is_inference_mode_enabled() or torch.compiler.is_compiling()
                    or pixels.device.index != torch.cuda.current_device()
                    or torch.cuda.is_current_stream_capturing()):
                return model.generate(**options)
            try:
                ready = self._prepare(model, pixels.device)
            except (KeyError, IndexError, AttributeError, TypeError, _ReplayUnavailable):
                self.disabled = True
                ready = False
            if not ready:
                return model.generate(**options)
            try:
                model.decoder.layers = self.layers
                return model.generate(**options)
            except _ReplayUnavailable:
                self.disabled = True
                self.layers = None
                logger.warning("Hayai CUDA replay unavailable; using the original decoder.", exc_info=True)
            finally:
                model.decoder.layers = self.original
            return model.generate(**options)
