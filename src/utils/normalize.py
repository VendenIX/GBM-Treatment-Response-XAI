import numpy as np

def normalize_minmax(data):
    """Normalise un tableau numpy dans la plage [0, 1]."""
    min_val = np.min(data)
    max_val = np.max(data)
    if max_val > min_val:
        return (data - min_val) / (max_val - min_val)
    return np.zeros_like(data)

def normalize_to_uint8(data: np.ndarray) -> np.ndarray:
    """Normalizes array to 0-255 uint8 for OpenCV."""
    min_val = np.min(data)
    max_val = np.max(data)
    if max_val > min_val:
        norm = (data - min_val) / (max_val - min_val)
    else:
        norm = np.zeros_like(data)
    return (norm * 255).astype(np.uint8)