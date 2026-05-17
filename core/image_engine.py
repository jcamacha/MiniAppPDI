"""
image_engine.py — Motor de Procesamiento de Imágenes (PDI)
Principio: Solo numpy arrays IN → numpy arrays OUT. Sin UI.
"""

import cv2
import numpy as np
from scipy import ndimage

# ── Intentar importar opencv-contrib para Thinning ──────────────────────────
try:
    import cv2.ximgproc as ximgproc
    HAS_XIMGPROC = True
except ImportError:
    HAS_XIMGPROC = False


# ════════════════════════════════════════════════════════════════════════════
#  1. PREPROCESAMIENTO
# ════════════════════════════════════════════════════════════════════════════

def convertir_grises(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 2:
        return img.copy()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def convertir_hsv(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return hsv


def ecualizar_histograma(img: np.ndarray) -> np.ndarray:
    gray = convertir_grises(img)
    return cv2.equalizeHist(gray)


def correccion_gamma(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    gray = convertir_grises(img)
    gamma = max(gamma, 0.01)
    inv_gamma = 1.0 / gamma
    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255 for i in range(256)
    ]).astype(np.uint8)
    return cv2.LUT(gray, table)


# ════════════════════════════════════════════════════════════════════════════
#  2. OPERACIONES LÓGICAS / ARITMÉTICAS
# ════════════════════════════════════════════════════════════════════════════

def _resize_secundaria(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Redimensiona img2 al tamaño de img1 si difieren."""
    if img1.shape[:2] != img2.shape[:2]:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    # Igualar canales
    if len(img1.shape) == 2 and len(img2.shape) == 3:
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    elif len(img1.shape) == 3 and len(img2.shape) == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    return img2


def op_and(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    img2 = _resize_secundaria(img1, img2)
    return cv2.bitwise_and(img1, img2)


def op_or(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    img2 = _resize_secundaria(img1, img2)
    return cv2.bitwise_or(img1, img2)


def op_xor(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    img2 = _resize_secundaria(img1, img2)
    return cv2.bitwise_xor(img1, img2)


def op_not(img: np.ndarray, _img2=None) -> np.ndarray:
    return cv2.bitwise_not(img)


def op_suma(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    img2 = _resize_secundaria(img1, img2)
    return cv2.add(img1, img2)


def op_resta(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    img2 = _resize_secundaria(img1, img2)
    return cv2.subtract(img1, img2)


def op_multiplicacion(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    img2 = _resize_secundaria(img1, img2)
    res = (img1.astype(np.float32) * img2.astype(np.float32) / 255.0)
    return np.clip(res, 0, 255).astype(np.uint8)


def op_blend(img1: np.ndarray, img2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    img2 = _resize_secundaria(img1, img2)
    alpha = max(0.0, min(1.0, alpha))
    return cv2.addWeighted(img1, alpha, img2, 1.0 - alpha, 0)


# ════════════════════════════════════════════════════════════════════════════
#  3. RUIDO
# ════════════════════════════════════════════════════════════════════════════

def ruido_sal_pimienta(img: np.ndarray, densidad: float = 0.05) -> np.ndarray:
    gray = convertir_grises(img)
    out = gray.copy()
    ruido = np.random.rand(*out.shape)
    out[ruido < densidad / 2] = 0
    out[ruido > 1.0 - densidad / 2] = 255
    return out


def ruido_gaussiano(img: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    gray = convertir_grises(img)
    gauss = np.random.normal(0, sigma, gray.shape)
    return np.clip(gray.astype(np.float32) + gauss, 0, 255).astype(np.uint8)


def ruido_multiplicativo(img: np.ndarray, varianza: float = 0.1) -> np.ndarray:
    gray = convertir_grises(img)
    gauss = np.random.normal(0, varianza ** 0.5, gray.shape)
    return np.clip(gray.astype(np.float32) * (1 + gauss), 0, 255).astype(np.uint8)


# ════════════════════════════════════════════════════════════════════════════
#  4. FILTRADO ESPACIAL
# ════════════════════════════════════════════════════════════════════════════

def _ensure_odd(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def filtro_promediador(img: np.ndarray, k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    k = _ensure_odd(k)
    return cv2.blur(gray, (k, k))


def filtro_gaussiano(img: np.ndarray, k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    k = _ensure_odd(k)
    return cv2.GaussianBlur(gray, (k, k), 0)


def filtro_mediana(img: np.ndarray, k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    k = _ensure_odd(k)
    return cv2.medianBlur(gray, k)


def filtro_bilateral(img: np.ndarray, d: int = 9) -> np.ndarray:
    gray = convertir_grises(img)
    d = max(1, int(d))
    return cv2.bilateralFilter(gray, d, 75, 75)


def filtro_moda(img: np.ndarray, k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    k_ef = min(_ensure_odd(k), 5)  # Limitado a 5x5 para rendimiento

    def _moda_ventana(valores):
        counts = np.bincount(valores.astype(np.int32))
        return counts.argmax()

    return ndimage.generic_filter(
        gray.astype(np.uint8), _moda_ventana, size=k_ef
    ).astype(np.uint8)


def filtro_maximo(img: np.ndarray, k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    k = _ensure_odd(k)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.dilate(gray, kernel)


def filtro_minimo(img: np.ndarray, k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    k = _ensure_odd(k)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.erode(gray, kernel)


# ════════════════════════════════════════════════════════════════════════════
#  5. BORDES
# ════════════════════════════════════════════════════════════════════════════

def borde_sobel(img: np.ndarray, k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    k = _ensure_odd(k)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    return cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5,
                           cv2.convertScaleAbs(gy), 0.5, 0)


def borde_prewitt(img: np.ndarray, _k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    kx = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
    ky = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    return cv2.add(cv2.filter2D(gray, -1, kx), cv2.filter2D(gray, -1, ky))


def borde_roberts(img: np.ndarray, _k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    kx = np.array([[1, 0], [0, -1]], dtype=np.float32)
    ky = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    return cv2.add(cv2.filter2D(gray, -1, kx), cv2.filter2D(gray, -1, ky))


def borde_canny(img: np.ndarray, umbral1: float = 100.0) -> np.ndarray:
    gray = convertir_grises(img)
    u1 = max(1, int(umbral1))
    u2 = min(255, u1 * 2)
    return cv2.Canny(gray, u1, u2)


def borde_laplaciano(img: np.ndarray, k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    k = _ensure_odd(k)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=k)
    return cv2.convertScaleAbs(lap)


# ════════════════════════════════════════════════════════════════════════════
#  6. UMBRALIZACIÓN
# ════════════════════════════════════════════════════════════════════════════

def umbral_manual(img: np.ndarray, valor: float = 127.0) -> np.ndarray:
    gray = convertir_grises(img)
    _, out = cv2.threshold(gray, int(valor), 255, cv2.THRESH_BINARY)
    return out


def umbral_otsu(img: np.ndarray, _v: float = 0) -> np.ndarray:
    gray = convertir_grises(img)
    _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out


def umbral_media_local(img: np.ndarray, block: float = 11.0) -> np.ndarray:
    gray = convertir_grises(img)
    b = _ensure_odd(int(block))
    b = max(3, b)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, b, 2)


def umbral_rango_color_hsv(img: np.ndarray, h_min: float = 15.0,
                            h_max: float = 40.0, s_min: float = 100.0,
                            s_max: float = 255.0, v_min: float = 100.0,
                            v_max: float = 255.0) -> np.ndarray:
    """Segmentación por rango de color en espacio HSV."""
    if len(img.shape) == 2:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img_bgr = img.copy()
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([int(h_min), int(s_min), int(v_min)])
    upper = np.array([int(h_max), int(s_max), int(v_max)])
    return cv2.inRange(img_hsv, lower, upper)


# ════════════════════════════════════════════════════════════════════════════
#  7. MORFOLOGÍA
# ════════════════════════════════════════════════════════════════════════════

def _get_kernel(k: int = 5) -> np.ndarray:
    k = _ensure_odd(k)
    return np.ones((k, k), np.uint8)


def morfo_erosion(img: np.ndarray, k: int = 5, iters: int = 1) -> np.ndarray:
    gray = convertir_grises(img)
    _, bin_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return cv2.erode(bin_img, _get_kernel(k), iterations=int(iters))


def morfo_dilatacion(img: np.ndarray, k: int = 5, iters: int = 1) -> np.ndarray:
    gray = convertir_grises(img)
    _, bin_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return cv2.dilate(bin_img, _get_kernel(k), iterations=int(iters))


def morfo_apertura(img: np.ndarray, k: int = 5, iters: int = 1) -> np.ndarray:
    gray = convertir_grises(img)
    _, bin_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, _get_kernel(k), iterations=int(iters))


def morfo_cierre(img: np.ndarray, k: int = 5, iters: int = 1) -> np.ndarray:
    gray = convertir_grises(img)
    _, bin_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, _get_kernel(k), iterations=int(iters))


def morfo_gradiente(img: np.ndarray, k: int = 5) -> np.ndarray:
    gray = convertir_grises(img)
    _, bin_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return cv2.morphologyEx(bin_img, cv2.MORPH_GRADIENT, _get_kernel(k))


def morfo_gradiente_interno(img: np.ndarray, k: int = 5) -> np.ndarray:
    gray = convertir_grises(img)
    kernel = _get_kernel(k)
    return cv2.subtract(gray, cv2.erode(gray, kernel))


def morfo_gradiente_externo(img: np.ndarray, k: int = 5) -> np.ndarray:
    gray = convertir_grises(img)
    kernel = _get_kernel(k)
    return cv2.subtract(cv2.dilate(gray, kernel), gray)


def morfo_top_hat(img: np.ndarray, k: int = 5) -> np.ndarray:
    gray = convertir_grises(img)
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, _get_kernel(k))


def morfo_black_hat(img: np.ndarray, k: int = 5) -> np.ndarray:
    gray = convertir_grises(img)
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _get_kernel(k))


def morfo_esqueleto(img: np.ndarray, k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    _, bin_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    kernel = _get_kernel(k)
    skel = np.zeros_like(bin_img)
    current = bin_img.copy()
    while True:
        eroded = cv2.erode(current, kernel)
        temp = cv2.dilate(eroded, kernel)
        temp = cv2.subtract(current, temp)
        skel = cv2.bitwise_or(skel, temp)
        current = eroded.copy()
        if cv2.countNonZero(current) == 0:
            break
    return skel


def morfo_thinning(img: np.ndarray, _k: int = 3) -> np.ndarray:
    gray = convertir_grises(img)
    _, bin_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    if HAS_XIMGPROC:
        return ximgproc.thinning(bin_img, thinningType=ximgproc.THINNING_ZHANGSUEN)
    return morfo_esqueleto(bin_img, k=3)


# ════════════════════════════════════════════════════════════════════════════
#  8. ANÁLISIS
# ════════════════════════════════════════════════════════════════════════════

def analisis_componentes_conexas(img: np.ndarray, area_minima: float = 0.0) -> np.ndarray:
    """Colorea cada componente conexa, filtrada por área mínima."""
    gray = convertir_grises(img)
    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_img, connectivity=8)

    h, w = labels.shape
    salida = np.zeros((h, w, 3), dtype=np.uint8)
    rng = np.random.default_rng(seed=42)
    colores = rng.integers(80, 255, size=(num_labels, 3), dtype=np.uint8)
    colores[0] = [0, 0, 0]

    objetos_validos = 0
    for etiq in range(1, num_labels):
        area = stats[etiq, cv2.CC_STAT_AREA]
        if area >= area_minima:
            salida[labels == etiq] = colores[etiq]
            objetos_validos += 1

    cv2.putText(salida, f"Objetos: {objetos_validos}", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    # Devolver en BGR para compatibilidad con el motor
    return salida


def analisis_contornos_exactos(img: np.ndarray, area_minima: float = 0.0) -> np.ndarray:
    """Dibuja el contorno exacto de cada objeto detectado (silueta precisa, no rectángulo)."""
    gray = convertir_grises(img)
    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contornos, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # Partir de la imagen original a color para que el contorno verde resalte
    salida = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img.copy()

    for c in contornos:
        if cv2.contourArea(c) >= area_minima:
            cv2.drawContours(salida, [c], -1, (0, 255, 0), 2)

    return salida


# ════════════════════════════════════════════════════════════════════════════
#  CATÁLOGO DE TÉCNICAS (para el Controller / UI)
# ════════════════════════════════════════════════════════════════════════════

CATEGORIAS = {
    "Preprocesamiento": {
        "Grises":             {"fn": convertir_grises,      "params": []},
        "HSV":                {"fn": convertir_hsv,         "params": []},
        "Ecualización":       {"fn": ecualizar_histograma,  "params": []},
        "Gamma":              {"fn": correccion_gamma,      "params": [("gamma", 0.1, 5.0, 1.0)]},
    },
    "Op. Lógicas/Aritméticas": {
        "AND":                {"fn": op_and,          "params": [], "necesita_secundaria": True},
        "OR":                 {"fn": op_or,           "params": [], "necesita_secundaria": True},
        "XOR":                {"fn": op_xor,          "params": [], "necesita_secundaria": True},
        "NOT":                {"fn": op_not,          "params": []},
        "Suma":               {"fn": op_suma,         "params": [], "necesita_secundaria": True},
        "Resta":              {"fn": op_resta,        "params": [], "necesita_secundaria": True},
        "Multiplicación":     {"fn": op_multiplicacion, "params": [], "necesita_secundaria": True},
        "Blend (Alpha)":      {"fn": op_blend,        "params": [("alpha", 0.0, 1.0, 0.5)], "necesita_secundaria": True},
    },
    "Ruido": {
        "Sal y Pimienta":            {"fn": ruido_sal_pimienta,    "params": [("densidad", 0.001, 0.5, 0.05)]},
        "Gaussiano":                 {"fn": ruido_gaussiano,       "params": [("sigma", 1.0, 100.0, 25.0)]},
        "Multiplicativo (Speckle)":  {"fn": ruido_multiplicativo,  "params": [("varianza", 0.01, 0.5, 0.1)]},
    },
    "Filtrado (Espacial)": {
        "Promediador": {"fn": filtro_promediador, "params": [("k", 1, 31, 3)]},
        "Gaussiano":   {"fn": filtro_gaussiano,   "params": [("k", 1, 31, 3)]},
        "Mediana":     {"fn": filtro_mediana,     "params": [("k", 1, 31, 3)]},
        "Bilateral":   {"fn": filtro_bilateral,   "params": [("d", 1, 20, 9)]},
        "Moda":        {"fn": filtro_moda,        "params": [("k", 1, 9, 3)]},
        "Máximo":      {"fn": filtro_maximo,      "params": [("k", 1, 31, 3)]},
        "Mínimo":      {"fn": filtro_minimo,      "params": [("k", 1, 31, 3)]},
    },
    "Bordes": {
        "Sobel":       {"fn": borde_sobel,       "params": [("k", 1, 7, 3)]},
        "Prewitt":     {"fn": borde_prewitt,     "params": []},
        "Roberts":     {"fn": borde_roberts,     "params": []},
        "Canny":       {"fn": borde_canny,       "params": [("umbral1", 1.0, 255.0, 100.0)]},
        "Laplaciano":  {"fn": borde_laplaciano,  "params": [("k", 1, 7, 3)]},
    },
    "Umbralización": {
        "Manual":           {"fn": umbral_manual,         "params": [("valor", 0.0, 255.0, 127.0)]},
        "Otsu":             {"fn": umbral_otsu,           "params": []},
        "Media Local":      {"fn": umbral_media_local,    "params": [("block", 3.0, 99.0, 11.0)]},
        "Rango Color (HSV)": {"fn": umbral_rango_color_hsv, "params": [
            ("h_min", 0.0, 179.0, 15.0), ("h_max", 0.0, 179.0, 40.0),
            ("s_min", 0.0, 255.0, 100.0), ("s_max", 0.0, 255.0, 255.0),
            ("v_min", 0.0, 255.0, 100.0), ("v_max", 0.0, 255.0, 255.0),
        ]},
    },
    "Morfología": {
        "Erosión":            {"fn": morfo_erosion,         "params": [("k", 1, 21, 5), ("iters", 1, 15, 1)]},
        "Dilatación":         {"fn": morfo_dilatacion,      "params": [("k", 1, 21, 5), ("iters", 1, 15, 1)]},
        "Apertura":           {"fn": morfo_apertura,        "params": [("k", 1, 21, 5), ("iters", 1, 15, 1)]},
        "Cierre":             {"fn": morfo_cierre,          "params": [("k", 1, 21, 5), ("iters", 1, 15, 1)]},
        "Gradiente":          {"fn": morfo_gradiente,       "params": [("k", 1, 21, 5)]},
        "Gradiente Interno":  {"fn": morfo_gradiente_interno, "params": [("k", 1, 21, 5)]},
        "Gradiente Externo":  {"fn": morfo_gradiente_externo, "params": [("k", 1, 21, 5)]},
        "Top Hat":            {"fn": morfo_top_hat,         "params": [("k", 1, 21, 5)]},
        "Black Hat":          {"fn": morfo_black_hat,       "params": [("k", 1, 21, 5)]},
        "Esqueleto":          {"fn": morfo_esqueleto,       "params": [("k", 1, 11, 3)]},
        "Thinning":           {"fn": morfo_thinning,        "params": []},
    },
    "Análisis": {
        "Componentes Conexas": {"fn": analisis_componentes_conexas, "params": [("area_minima", 0.0, 20000.0, 0.0)]},
        "Contornos Exactos":   {"fn": analisis_contornos_exactos,   "params": [("area_minima", 0.0, 20000.0, 0.0)]},
    },
}