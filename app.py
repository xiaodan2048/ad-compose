"""
商品广告图合成服务

输入：商品白底图（base64 / data URI / URL）+ 生成好的背景图 URL + 版式参数
输出：合成后的广告图（二进制 image/jpeg 或 image/png）

核心保证：商品像素来自用户原图，只做几何缩放和轻微色彩协调，
不经过任何生成模型，因此颜色、材质、Logo、包装文字不可能出错。
"""

import base64
import io
import os
import threading
from typing import Optional, Tuple

import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from PIL import Image, ImageChops, ImageFilter
from pydantic import BaseModel, Field
from rembg import new_session, remove

app = FastAPI(title="Product Ad Compose Service", version="1.0.0")

# isnet-general-use 对商品类目的边缘质量优于默认 u2net
# 低内存实例（512MB）请把 RMBG_MODEL 设为 u2netp
_RMBG_MODEL = os.getenv("RMBG_MODEL", "isnet-general-use")

# 懒加载：模型首次使用时才下载和初始化。
# 这样服务能立刻启动并通过健康检查，不会因为下载 179MB 模型而被平台判定为启动失败。
_session = None
_session_lock = threading.Lock()


def get_session():
    global _session
    if _session is None:
        with _session_lock:
            if _session is None:
                _session = new_session(_RMBG_MODEL)
    return _session


def _warmup():
    try:
        get_session()
    except Exception as exc:  # noqa: BLE001
        print("模型预热失败，将在首次请求时重试：%s" % exc, flush=True)


@app.on_event("startup")
def on_startup():
    # 后台预热，不阻塞启动
    threading.Thread(target=_warmup, daemon=True).start()

MAX_SIDE = int(os.getenv("MAX_OUTPUT_SIDE", "3000"))
# 输入图先降采样再抠图，防止大图在小内存实例上把进程撑爆
MAX_INPUT_SIDE = int(os.getenv("MAX_INPUT_SIDE", "2400"))
# 抠图在这个尺寸上进行，蒙版再放大回原图。
# alpha matting 内存开销与像素数成正比且系数很大，必须限制在小图上做。
MATTE_SIDE = int(os.getenv("MATTE_SIDE", "1024"))
ALPHA_MATTING = os.getenv("ALPHA_MATTING", "1") not in ("0", "false", "False")
FETCH_TIMEOUT = int(os.getenv("FETCH_TIMEOUT", "60"))


# ----------------------------------------------------------------------
# 请求模型
# ----------------------------------------------------------------------
class Layout(BaseModel):
    anchor: str = "bottom_center"
    product_scale: float = Field(0.55, ge=0.1, le=0.95)
    offset_x: float = Field(0.0, ge=-0.4, le=0.4)
    offset_y: float = Field(0.0, ge=-0.4, le=0.4)
    light_direction: str = "top_left"
    shadow_strength: float = Field(0.45, ge=0.0, le=1.0)
    surface_reflection: float = Field(0.12, ge=0.0, le=0.5)
    harmonize: float = Field(0.10, ge=0.0, le=0.4)
    is_reflective: bool = False
    cutout_difficulty: str = "medium"


class OutputSpec(BaseModel):
    width: int = Field(1500, ge=256, le=MAX_SIDE)
    height: int = Field(1500, ge=256, le=MAX_SIDE)
    format: str = "jpeg"
    quality: int = Field(92, ge=60, le=100)


class ComposeRequest(BaseModel):
    product_image: str
    background_url: Optional[str] = None
    background_image: Optional[str] = None
    layout: Layout = Layout()
    output: OutputSpec = OutputSpec()


# ----------------------------------------------------------------------
# 图片读取
# ----------------------------------------------------------------------
def load_image(source: str) -> Image.Image:
    source = (source or "").strip()
    if not source:
        raise ValueError("图片来源为空")

    if source.startswith("data:"):
        source = source.split(",", 1)[1]

    if source.startswith("http://") or source.startswith("https://"):
        resp = requests.get(source, timeout=FETCH_TIMEOUT)
        resp.raise_for_status()
        raw = resp.content
    else:
        raw = base64.b64decode(source)

    return Image.open(io.BytesIO(raw))


# ----------------------------------------------------------------------
# 抠图
# ----------------------------------------------------------------------
def cutout(image: Image.Image, difficulty: str) -> Image.Image:
    """返回裁到外接矩形的 RGBA 商品图。

    抠图在缩小的副本上进行，得到的 alpha 蒙版再放大回原尺寸、套用到原始
    像素上。边缘定位精度够用，商品细节保持原图分辨率，内存峰值大幅下降。
    """
    image = image.convert("RGBA")

    if max(image.size) > MAX_INPUT_SIDE:
        ratio = MAX_INPUT_SIDE / max(image.size)
        image = image.resize(
            (max(1, int(image.width * ratio)), max(1, int(image.height * ratio))),
            Image.LANCZOS,
        )

    # 已带干净 alpha 通道的 PNG 直接沿用，不再抠一遍
    alpha = np.array(image.getchannel("A"))
    if alpha.min() < 240 and (alpha < 16).mean() > 0.05:
        result = image
    else:
        work = image
        if max(image.size) > MATTE_SIDE:
            ratio = MATTE_SIDE / max(image.size)
            work = image.resize(
                (max(1, int(image.width * ratio)),
                 max(1, int(image.height * ratio))),
                Image.LANCZOS,
            )

        cut = remove(
            work,
            session=get_session(),
            alpha_matting=ALPHA_MATTING,
            alpha_matting_foreground_threshold=250,
            alpha_matting_background_threshold=8,
            alpha_matting_erode_size=2 if difficulty == "high" else 4,
            post_process_mask=True,
        ).convert("RGBA")

        mask = cut.getchannel("A")
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.LANCZOS)
        result = image.copy()
        result.putalpha(mask)
        del cut, work

    a = result.getchannel("A")
    a = a.filter(ImageFilter.GaussianBlur(0.6))
    a = a.point(lambda v: 0 if v < 24 else min(255, int((v - 24) * 255 / 231)))
    result.putalpha(a)

    bbox = result.getchannel("A").getbbox()
    if bbox is None:
        raise ValueError("抠图结果为空，请确认上传的是商品白底图")
    return result.crop(bbox)

# ----------------------------------------------------------------------
# 背景
# ----------------------------------------------------------------------
def fit_cover(image: Image.Image, size: Tuple[int, int]) -> Image.Image:
    tw, th = size
    image = image.convert("RGB")
    sw, sh = image.size
    scale = max(tw / sw, th / sh)
    nw, nh = max(tw, int(sw * scale + 0.5)), max(th, int(sh * scale + 0.5))
    image = image.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - tw) // 2, (nh - th) // 2
    return image.crop((left, top, left + tw, top + th))


# ----------------------------------------------------------------------
# 版式计算
# ----------------------------------------------------------------------
def place(
    product: Image.Image, canvas: Tuple[int, int], layout: Layout
) -> Tuple[Image.Image, int, int]:
    cw, ch = canvas
    pw, ph = product.size

    target_h = ch * layout.product_scale
    scale = target_h / ph
    # 宽度兜底：细宽商品不能超出画面 82%
    if pw * scale > cw * 0.82:
        scale = cw * 0.82 / pw

    nw, nh = max(1, int(pw * scale + 0.5)), max(1, int(ph * scale + 0.5))
    product = product.resize((nw, nh), Image.LANCZOS)

    # ax 是水平中心比例；baseline 是商品底边所在的高度比例，None 表示垂直居中。
    # 用底边而不是重心定位，细高和扁宽商品才会落在同一条视觉地平线上。
    anchors = {
        "center": (0.50, None),
        "bottom_center": (0.50, 0.86),
        "lower_left": (0.34, 0.84),
        "lower_right": (0.66, 0.84),
    }
    ax, baseline = anchors.get(layout.anchor, anchors["bottom_center"])
    ax += layout.offset_x

    x = int(cw * ax - nw / 2)
    if baseline is None:
        y = int((ch - nh) / 2 + ch * layout.offset_y)
    else:
        y = int(ch * (baseline + layout.offset_y) - nh)

    # 保证不出血
    margin = int(min(cw, ch) * 0.03)
    x = max(margin, min(x, cw - nw - margin))
    y = max(margin, min(y, ch - nh - margin))
    return product, x, y


# ----------------------------------------------------------------------
# 阴影
# ----------------------------------------------------------------------
LIGHT_OFFSET = {
    "top_left": (1.0, 0.30),
    "top_right": (-1.0, 0.30),
    "top": (0.0, 0.22),
    "front": (0.0, 0.14),
}


def build_shadow(
    mask: Image.Image, canvas: Tuple[int, int], x: int, y: int, layout: Layout
) -> Image.Image:
    """
    两层阴影：
      - cast  投影：被压扁并按光源方向偏移的商品剪影，大范围模糊
      - contact 接触阴影：紧贴商品底部的一条深色窄影，负责"落地感"
    """
    cw, ch = canvas
    mw, mh = mask.size
    dx_dir, dy_ratio = LIGHT_OFFSET.get(
        layout.light_direction, LIGHT_OFFSET["top_left"]
    )

    shadow = Image.new("L", (cw, ch), 0)

    # --- 投影 ---
    squash = 0.32 if layout.light_direction != "front" else 0.18
    cast = mask.resize((mw, max(1, int(mh * squash))), Image.LANCZOS)
    cast_x = int(x + dx_dir * mw * 0.16)
    cast_y = int(y + mh - cast.size[1] * 0.55 + mh * dy_ratio * 0.10)
    layer = Image.new("L", (cw, ch), 0)
    layer.paste(cast, (cast_x, cast_y))
    layer = layer.filter(ImageFilter.GaussianBlur(max(4, int(min(cw, ch) * 0.022))))
    shadow = ImageChops.lighter(shadow, layer.point(lambda v: int(v * 0.72)))

    # --- 接触阴影 ---
    strip_h = max(1, int(mh * 0.14))
    strip = mask.crop((0, mh - strip_h, mw, mh))
    strip = strip.resize((int(mw * 1.02), max(1, int(mh * 0.055))), Image.LANCZOS)
    layer = Image.new("L", (cw, ch), 0)
    layer.paste(strip, (int(x - mw * 0.01), int(y + mh - strip.size[1] * 0.5)))
    layer = layer.filter(ImageFilter.GaussianBlur(max(2, int(min(cw, ch) * 0.005))))
    # 接触阴影比投影更深，是"落地感"的主要来源
    shadow = ImageChops.lighter(shadow, layer.point(lambda v: min(255, int(v * 1.15))))

    return shadow.point(lambda v: int(v * layout.shadow_strength))


def build_reflection(
    product: Image.Image, canvas: Tuple[int, int], x: int, y: int, strength: float
) -> Tuple[Image.Image, Tuple[int, int]]:
    pw, ph = product.size
    refl = product.transpose(Image.FLIP_TOP_BOTTOM)
    rh = max(1, int(ph * 0.35))
    refl = refl.crop((0, 0, pw, rh))

    grad = np.linspace(strength, 0.0, rh, dtype=np.float32)[:, None]
    a = np.array(refl.getchannel("A"), dtype=np.float32) * grad
    refl.putalpha(Image.fromarray(a.clip(0, 255).astype(np.uint8)))
    refl = refl.filter(ImageFilter.GaussianBlur(max(1, int(min(canvas) * 0.003))))
    return refl, (x, y + ph)


# ----------------------------------------------------------------------
# 色彩协调
# ----------------------------------------------------------------------
def harmonize(
    product: Image.Image, background: Image.Image, x: int, y: int, amount: float
) -> Image.Image:
    """把商品所在区域的环境色以低强度渗透到商品上，消除贴纸感。"""
    if amount <= 0:
        return product

    pw, ph = product.size
    pad = int(max(pw, ph) * 0.35)
    region = background.crop(
        (
            max(0, x - pad),
            max(0, y - pad),
            min(background.width, x + pw + pad),
            min(background.height, y + ph + pad),
        )
    )
    mean = np.array(region.resize((1, 1), Image.LANCZOS).convert("RGB"))[0, 0]

    rgb = np.array(product.convert("RGB"), dtype=np.float32)
    tint = mean.astype(np.float32)[None, None, :]
    # 亮部少受影响，暗部多受影响，更接近真实环境光反弹
    lum = rgb.mean(axis=2, keepdims=True) / 255.0
    weight = amount * (1.0 - lum * 0.55)
    rgb = rgb * (1 - weight) + tint * weight

    out = Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).convert("RGBA")
    out.putalpha(product.getchannel("A"))
    return out


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "rmbg_model": _RMBG_MODEL,
        "model_loaded": _session is not None,
        "matte_side": MATTE_SIDE,
        "alpha_matting": ALPHA_MATTING,
    }


@app.post("/compose")
def compose(req: ComposeRequest):
    try:
        canvas = (req.output.width, req.output.height)

        # 1. 商品抠图（来自用户原图，全程不进生成模型）
        try:
            product_src = load_image(req.product_image)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=400, detail="商品图读取失败：%s" % exc
            )
        product = cutout(product_src, req.layout.cutout_difficulty)

        # 2. 背景
        source = req.background_url or req.background_image
        if not source:
            raise ValueError("缺少背景图，background_url 与 background_image 至少提供一个")
        try:
            background = fit_cover(load_image(source), canvas)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502, detail="背景图下载失败：%s" % exc
            )

        # 3. 版式
        product, px, py = place(product, canvas, req.layout)
        mask = product.getchannel("A")

        scene = background.copy()

        # 4. 倒影（先于阴影，压在阴影下方）
        if req.layout.surface_reflection > 0.01:
            refl, pos = build_reflection(
                product, canvas, px, py, req.layout.surface_reflection
            )
            scene.paste(refl, pos, refl)

        # 5. 阴影：乘法压暗，比直接覆盖深色更接近真实光照
        shadow = build_shadow(mask, canvas, px, py, req.layout)
        s = np.array(shadow, dtype=np.float32)[:, :, None] / 255.0
        arr = np.array(scene, dtype=np.float32) * (1.0 - s * 0.88)
        scene = Image.fromarray(arr.clip(0, 255).astype(np.uint8))

        # 6. 色彩协调后贴入商品
        product = harmonize(product, scene, px, py, req.layout.harmonize)
        scene.paste(product, (px, py), product)

        # 7. 轻微锐化，补偿缩放带来的软化
        scene = scene.filter(
            ImageFilter.UnsharpMask(radius=1.4, percent=55, threshold=3)
        )

        buf = io.BytesIO()
        fmt = req.output.format.lower()
        if fmt in ("jpg", "jpeg"):
            scene.save(buf, "JPEG", quality=req.output.quality, subsampling=0)
            media = "image/jpeg"
        else:
            scene.save(buf, "PNG", optimize=True)
            media = "image/png"

        return Response(
            content=buf.getvalue(),
            media_type=media,
            headers={
                "Content-Disposition": 'inline; filename="advertisement.%s"'
                % ("jpg" if media == "image/jpeg" else "png")
            },
        )

    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(status_code=500, content={"detail": "合成失败：%s" % exc})
