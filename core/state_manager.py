"""
state_manager.py — Gestor del Pipeline y Estado de la Aplicación
Responsabilidades: historial, deshacer, exportación de script y paso a paso.
"""

import os
import cv2
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class PipelineStep:
    """Representa un paso aplicado en el pipeline."""
    numero: int
    categoria: str
    tecnica: str
    parametros: Dict[str, Any]
    imagen_resultado: np.ndarray  # Resultado de este paso (full-res)


class StateManager:
    """
    Gestiona el estado del laboratorio PDI.
    - Guarda imagen original y base acumulativa.
    - Mantiene historial completo de pasos.
    - Permite deshacer (undo) paso a paso.
    - Exporta scripts .py autónomos y guarda imágenes por paso.
    """

    def __init__(self):
        self._img_original: Optional[np.ndarray] = None
        self._img_secundaria: Optional[np.ndarray] = None
        self._img_base: Optional[np.ndarray] = None          # Resultado acumulativo
        self._img_preview: Optional[np.ndarray] = None        # Vista previa (no comprometida)
        self._filepath_principal: str = ""
        self._filepath_secundaria: str = ""
        self._pipeline: List[PipelineStep] = []

    # ── Propiedades ──────────────────────────────────────────────────────────

    @property
    def img_original(self) -> Optional[np.ndarray]:
        return self._img_original

    @property
    def img_secundaria(self) -> Optional[np.ndarray]:
        return self._img_secundaria

    @property
    def img_base(self) -> Optional[np.ndarray]:
        return self._img_base

    @property
    def img_preview(self) -> Optional[np.ndarray]:
        return self._img_preview

    @property
    def pipeline(self) -> List[PipelineStep]:
        return self._pipeline

    @property
    def filepath_principal(self) -> str:
        return self._filepath_principal

    @property
    def tiene_imagen(self) -> bool:
        return self._img_original is not None

    @property
    def tiene_secundaria(self) -> bool:
        return self._img_secundaria is not None

    # ── Carga de imágenes ────────────────────────────────────────────────────

    def cargar_imagen_principal(self, filepath: str) -> bool:
        img = cv2.imread(filepath)
        if img is None:
            return False
        self._img_original = img
        self._img_base = img.copy()
        self._img_preview = img.copy()
        self._filepath_principal = filepath
        self._pipeline.clear()
        return True

    def cargar_imagen_secundaria(self, filepath: str) -> bool:
        img = cv2.imread(filepath)
        if img is None:
            return False
        self._img_secundaria = img
        self._filepath_secundaria = filepath
        return True

    # ── Gestión del pipeline ─────────────────────────────────────────────────

    def set_preview(self, img: np.ndarray):
        """Actualiza la vista previa (no compromete el pipeline)."""
        self._img_preview = img

    def aplicar_paso(self, categoria: str, tecnica: str,
                     parametros: Dict[str, Any], resultado: np.ndarray):
        """Confirma el paso actual al pipeline y actualiza la imagen base."""
        paso = PipelineStep(
            numero=len(self._pipeline) + 1,
            categoria=categoria,
            tecnica=tecnica,
            parametros=parametros.copy(),
            imagen_resultado=resultado.copy()
        )
        self._pipeline.append(paso)
        self._img_base = resultado.copy()
        self._img_preview = resultado.copy()

    def deshacer(self) -> bool:
        """Elimina el último paso y regresa al estado anterior."""
        if not self._pipeline:
            return False
        self._pipeline.pop()
        if self._pipeline:
            self._img_base = self._pipeline[-1].imagen_resultado.copy()
        else:
            self._img_base = self._img_original.copy()
        self._img_preview = self._img_base.copy()
        return True

    def reiniciar(self):
        """Borra todo el historial y regresa a la imagen original."""
        if self._img_original is not None:
            self._img_base = self._img_original.copy()
            self._img_preview = self._img_original.copy()
        self._pipeline.clear()

    def get_historial_texto(self) -> List[str]:
        """Devuelve el historial como lista de strings para la UI."""
        lineas = []
        for paso in self._pipeline:
            params_str = ", ".join(f"{k}={v}" for k, v in paso.parametros.items())
            lineas.append(f"[{paso.numero}] {paso.categoria} > {paso.tecnica}"
                          + (f" ({params_str})" if params_str else ""))
        return lineas

    # ── Exportación ──────────────────────────────────────────────────────────

    def exportar_reporte(self, directorio_salida: str = "reporte_pdi") -> str:
        """
        Genera:
        1. Un script .py autónomo que reproduce el pipeline completo.
        2. Las imágenes de cada paso guardadas en subdirectorio.
        Retorna la ruta del script generado.
        """
        if not self._pipeline:
            raise ValueError("El pipeline está vacío. Aplica al menos un paso.")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        carpeta = os.path.join(directorio_salida, f"reporte_{timestamp}")
        carpeta_imgs = os.path.join(carpeta, "pasos")
        os.makedirs(carpeta_imgs, exist_ok=True)

        # Guardar imagen original
        if self._img_original is not None:
            cv2.imwrite(os.path.join(carpeta_imgs, "00_original.png"), self._img_original)

        # Guardar imagen de cada paso
        for paso in self._pipeline:
            nombre = f"{paso.numero:02d}_{paso.categoria}_{paso.tecnica}.png".replace(" ", "_")
            ruta = os.path.join(carpeta_imgs, nombre)
            cv2.imwrite(ruta, paso.imagen_resultado)

        # Generar script Python
        ruta_script = os.path.join(carpeta, "pipeline_exportado.py")
        script = self._generar_script()
        with open(ruta_script, "w", encoding="utf-8") as f:
            f.write(script)

        return ruta_script

    def _generar_script(self) -> str:
        """
        Genera un script Python 100 % ejecutable que reproduce el pipeline completo.

        Estrategia:
        - Importa `image_engine.CATEGORIAS` para reutilizar las funciones PDI reales.
        - Añade `sys.path` para que el import funcione aunque el script se ejecute
          desde la carpeta del reporte (que está dentro del proyecto).
        - Por cada paso itera y llama a la función real con los parámetros guardados.
        - Si el paso requiere imagen secundaria, emite el `cv2.imread` correspondiente.
        - La visualización final muestra original vs resultado con Matplotlib.
        """
        fecha      = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ruta_orig  = self._filepath_principal.replace("\\", "/")
        ruta_sec   = self._filepath_secundaria.replace("\\", "/") if self._filepath_secundaria else ""

        # ── Detectar si algún paso usa imagen secundaria ──────────────────────
        usa_secundaria = any(
            paso.categoria == "Op. Lógicas/Aritméticas"
            or paso.categoria in ("Op. Lógicas/Aritméticas",)
            for paso in self._pipeline
        )
        # Más preciso: revisar el catálogo directamente
        from core.image_engine import CATEGORIAS as _CAT
        pasos_con_sec = {
            paso.numero
            for paso in self._pipeline
            if _CAT.get(paso.categoria, {}).get(paso.tecnica, {}).get("necesita_secundaria", False)
        }

        lineas: list[str] = []

        # ── Encabezado y imports ──────────────────────────────────────────────
        lineas += [
            f"# {'=' * 58}",
            f"# Script generado automáticamente — PDI Lab",
            f"# Fecha: {fecha}",
            f"# Pipeline: {len(self._pipeline)} paso(s)",
            f"# {'=' * 58}",
            "",
            "import sys, os",
            "import cv2",
            "import numpy as np",
            "import matplotlib.pyplot as plt",
            "",
            "# Asegura que Python encuentre el paquete 'core' del proyecto.",
            "# Sube dos niveles: pasos/ -> reporte_TIMESTAMP/ -> directorio_salida/",
            "# Ajusta esta ruta si mueves el script fuera de la carpeta del reporte.",
            "_PROYECTO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))",
            "if _PROYECTO not in sys.path:",
            "    sys.path.insert(0, _PROYECTO)",
            "",
            "from core.image_engine import CATEGORIAS",
            "",
        ]

        # ── Helper inline para aplicar un paso ───────────────────────────────
        lineas += [
            "# ── Motor de procesamiento ──────────────────────────────────────",
            "def _aplicar(img_base, categoria, tecnica, parametros, img_sec=None):",
            "    info = CATEGORIAS.get(categoria, {}).get(tecnica)",
            "    if info is None:",
            "        raise ValueError(f'Técnica no encontrada: {categoria} > {tecnica}')",
            "    fn = info['fn']",
            "    necesita_sec = info.get('necesita_secundaria', False)",
            "    if necesita_sec:",
            "        if img_sec is None:",
            "            raise ValueError(f'El paso \"{tecnica}\" requiere imagen secundaria.')",
            "        resultado = fn(img_base, img_sec, **parametros)",
            "    else:",
            "        resultado = fn(img_base, **parametros)",
            "    # Normalizar a BGR 3 canales",
            "    if isinstance(resultado, np.ndarray) and len(resultado.shape) == 2:",
            "        resultado = cv2.cvtColor(resultado, cv2.COLOR_GRAY2BGR)",
            "    return resultado",
            "",
        ]

        # ── Carga de imágenes ─────────────────────────────────────────────────
        lineas += [
            "# ── Carga de imágenes ───────────────────────────────────────────",
            f"img_base = cv2.imread(r'{ruta_orig}')",
            f"assert img_base is not None, 'No se encontró la imagen principal: {ruta_orig}'",
            "img_original = img_base.copy()",
            "",
        ]

        if pasos_con_sec:
            if ruta_sec:
                lineas += [
                    f"img_secundaria = cv2.imread(r'{ruta_sec}')",
                    f"assert img_secundaria is not None, 'No se encontró la imagen secundaria: {ruta_sec}'",
                    "",
                ]
            else:
                lineas += [
                    "# ⚠ Algunos pasos requieren imagen secundaria pero no se guardó la ruta.",
                    "# Descomenta y ajusta la siguiente línea:",
                    "# img_secundaria = cv2.imread(r'ruta/a/imagen_secundaria.jpg')",
                    "img_secundaria = None",
                    "",
                ]

        # ── Pasos del pipeline ────────────────────────────────────────────────
        lineas.append("# ── Pipeline ────────────────────────────────────────────────")

        for paso in self._pipeline:
            params_repr = repr(paso.parametros)           # dict literal exacto
            usa_sec     = paso.numero in pasos_con_sec
            sec_arg     = "img_secundaria" if usa_sec else "None"

            lineas += [
                "",
                f"# Paso {paso.numero}: {paso.categoria}  ›  {paso.tecnica}",
            ]
            if paso.parametros:
                params_comentario = ", ".join(
                    f"{k}={v!r}" for k, v in paso.parametros.items()
                )
                lineas.append(f"# Parámetros: {params_comentario}")

            lineas.append(
                f"img_base = _aplicar(img_base, {paso.categoria!r}, {paso.tecnica!r}, "
                f"{params_repr}, {sec_arg})"
            )

        # ── Visualización ─────────────────────────────────────────────────────
        n_pasos = len(self._pipeline)
        lineas += [
            "",
            "# ── Visualización final ─────────────────────────────────────────",
            f"fig, axes = plt.subplots(1, 2, figsize=(13, 5))",
            f"fig.suptitle('PDI Lab — Pipeline de {n_pasos} paso(s)', fontsize=13)",
            "",
            "def _show(ax, img, titulo):",
            "    if len(img.shape) == 3:",
            "        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))",
            "    else:",
            "        ax.imshow(img, cmap='gray')",
            "    ax.set_title(titulo, fontsize=10)",
            "    ax.axis('off')",
            "",
            "_show(axes[0], img_original, 'Original')",
            "_show(axes[1], img_base,     'Resultado Final')",
            "plt.tight_layout()",
            "plt.show()",
            "",
        ]

        return "\n".join(lineas)