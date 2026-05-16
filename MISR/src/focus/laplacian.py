from __future__ import annotations

import cv2
import numpy as np

from .tenengrad import ensure_gray_uint8


def laplacian_map(
    img: np.ndarray,
    ksize: int = 3,
    smooth_ksize: int = 5,
    use_abs: bool = True,
    square_response: bool = False,
) -> np.ndarray:
    """
    基于 Laplacian 的 focus map。

    参数:
        img: 输入图像，支持灰度或 BGR
        ksize: Laplacian 卷积核大小，常用 1 / 3 / 5
        smooth_ksize: 输出响应图的高斯平滑核大小，<=1 表示不平滑
        use_abs: 是否对 Laplacian 响应取绝对值
        square_response: 是否对响应平方，增强强响应区域

    返回:
        float32，shape 与输入灰度图一致
    """
    gray = ensure_gray_uint8(img)

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=ksize)

    if use_abs:
        score = np.abs(lap)
    else:
        score = lap

    if square_response:
        score = score * score

    if smooth_ksize and smooth_ksize > 1:
        score = cv2.GaussianBlur(score, (smooth_ksize, smooth_ksize), 0)

    return score.astype(np.float32)