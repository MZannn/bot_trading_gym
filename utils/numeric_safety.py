"""
utils/numeric_safety.py - Helper functions untuk numeric stability
"""

import numpy as np
import pandas as pd


def safe_division(numerator, denominator, default=0.0):
    """Safe division dengan handling division by zero"""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(denominator != 0, numerator / denominator, default)
    return np.nan_to_num(result, nan=default, posinf=1e6, neginf=-1e6)


def clip_extreme_values(arr, lower_quantile=0.01, upper_quantile=0.99):
    """Clip extreme values berdasarkan quantile"""
    if len(arr) == 0:
        return arr

    arr = np.asarray(arr)

    # Calculate quantiles
    q_low = np.quantile(arr, lower_quantile)
    q_high = np.quantile(arr, upper_quantile)

    # Clip values
    return np.clip(arr, q_low, q_high)


def ensure_finite_array(arr, fill_value=0.0):
    """Replace non-finite values dengan fill_value"""
    arr = np.asarray(arr)
    arr = np.where(np.isfinite(arr), arr, fill_value)
    return arr


def safe_normalize(arr, epsilon=1e-10):
    """Normalize array dengan safety dari division by zero"""
    arr = ensure_finite_array(arr)

    arr_min = arr.min()
    arr_max = arr.max()

    if arr_max - arr_min < epsilon:
        return np.zeros_like(arr)

    return (arr - arr_min) / (arr_max - arr_min)


def safe_standardize(arr, epsilon=1e-10):
    """Standardize array (z-score) dengan safety"""
    arr = ensure_finite_array(arr)

    arr_mean = arr.mean()
    arr_std = arr.std()

    if arr_std < epsilon:
        return np.zeros_like(arr)

    return (arr - arr_mean) / arr_std
