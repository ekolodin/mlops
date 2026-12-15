"""Проверка экспорта энкодера с одним эмбеддингом на объект."""

import numpy as np


def check_export(session, inputs, reference, *, rtol=1e-3, atol=1e-4):
    """Сравнить выход ONNX Runtime с результатом PyTorch на том же батче.

    session — открытая InferenceSession. inputs связывает имена входов ONNX
    с массивами NumPy. reference — выход PyTorch, перенесённый на CPU и
    преобразованный в NumPy, формы [B, D]. D — размерность эмбеддинга модели.
    Возвращает максимальную абсолютную ошибку.
    """
    if not inputs:
        raise ValueError("Передайте хотя бы один вход модели.")

    batch_size = next(iter(inputs.values())).shape[0]
    if batch_size == 0:
        raise ValueError("Для сравнения нужен непустой батч.")

    actual, = session.run(None, inputs)
    for name, array in (("PyTorch", reference), ("ONNX", actual)):
        if array.ndim != 2 or array.shape[0] != batch_size or array.shape[1] == 0:
            raise ValueError(f"{name}: ожидали [{batch_size}, D] с D > 0, получили {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name}: в выходе есть NaN или бесконечность")

    if actual.shape != reference.shape:
        raise ValueError(f"Формы не совпали: PyTorch {reference.shape}, ONNX {actual.shape}")

    np.testing.assert_allclose(actual, reference, rtol=rtol, atol=atol)
    return float(np.max(np.abs(actual - reference)))
