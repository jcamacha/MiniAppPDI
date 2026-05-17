"""
dialogs.py — Diálogos del Laboratorio PDI  (v3 — Ventana de Procesamiento + Histograma)

ProcessingDialog : ventana flotante con Base | Preview en tiempo real.
                   Se abre automáticamente al seleccionar una técnica o mover sliders.
                   Se cierra al pulsar "Aplicar Paso".

HistogramDialog  : ventana modal bajo demanda desde el botón 📊.
                   Grafica el histograma de la imagen base actual.
"""

import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import cv2

# ── Paleta Soft Light ────────────────────────────────────────────────────────
CLR_BG        = "#EAEAEB"
CLR_PANEL     = "#F5F5F5"
CLR_WHITE     = "#FFFFFF"
CLR_TEXT_MAIN = "#2B2B2B"
CLR_TEXT_SEC  = "#7A7A7A"
CLR_BTN_DARK  = "#1E1E20"
CLR_BTN_DK_HV = "#3A3A3E"
CLR_ACCENT1   = "#9A8CFF"
CLR_ACCENT2   = "#FF8C69"
CLR_BORDER    = "#DEDEDE"
CLR_ACCENT_DIM = "#C5BFFF"

MPL_FIG_BG = "#F5F5F5"
MPL_AX_BG  = "#FFFFFF"
MPL_TEXT   = "#2B2B2B"
MPL_SPINE  = "#DEDEDE"

CANALES_COLOR = [("B", "#5B9BD5"), ("G", "#70AD47"), ("R", "#FF4B4B")]


# ════════════════════════════════════════════════════════════════════════════
#  VENTANA DE PROCESAMIENTO — Base | Preview en tiempo real
# ════════════════════════════════════════════════════════════════════════════

class ProcessingDialog(ctk.CTkToplevel):
    """
    Ventana flotante no-modal que muestra:
    - Columna izquierda : Imagen Base (estado acumulado actual)
    - Columna derecha   : Vista Previa (resultado del filtro en tiempo real, proxy)

    El Controller la crea, la actualiza con update() y la destruye al aplicar el paso.
    El usuario puede cerrarla manualmente; el Controller la reabre la próxima vez.
    """

    def __init__(self, parent, titulo_tecnica: str,
                 img_base: np.ndarray, img_preview: np.ndarray):
        super().__init__(parent)
        self.title(f"Procesamiento — {titulo_tecnica}")
        self.geometry("860x460")
        self.resizable(True, True)
        self.configure(fg_color=CLR_BG)

        # No modal — deja que el usuario interactúe con la ventana principal
        self.transient(parent)

        self._build(titulo_tecnica)
        self.update_images(img_base, img_preview)

    # ── Construcción ─────────────────────────────────────────────────────────

    def _build(self, titulo: str):
        # Encabezado
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=20, pady=(14, 6))

        ctk.CTkLabel(
            hdr, text=f"🔬  {titulo}",
            font=ctk.CTkFont(family="Segoe UI", size=15, weight="bold"),
            text_color=CLR_TEXT_MAIN,
        ).pack(side="left")

        ctk.CTkLabel(
            hdr, text="Base  ↔  Vista Previa (Proxy)",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color=CLR_TEXT_SEC,
        ).pack(side="left", padx=14)

        # Panel flotante con matplotlib
        card = ctk.CTkFrame(self, corner_radius=18, fg_color=CLR_PANEL)
        card.pack(fill="both", expand=True, padx=20, pady=(0, 6))

        self._fig = Figure(figsize=(9, 4.2), dpi=96)
        self._fig.patch.set_facecolor(MPL_FIG_BG)

        self._ax_base    = self._fig.add_subplot(1, 2, 1)
        self._ax_preview = self._fig.add_subplot(1, 2, 2)
        self._style_ax(self._ax_base,    "Imagen Base")
        self._style_ax(self._ax_preview, "Vista Previa")

        self._fig.tight_layout(pad=2.2)

        self._canvas = FigureCanvasTkAgg(self._fig, master=card)
        self._canvas.get_tk_widget().configure(bg=CLR_PANEL)
        self._canvas.get_tk_widget().pack(fill="both", expand=True,
                                          padx=10, pady=10)
        self._canvas.draw()

    # ── Estilo de ejes ────────────────────────────────────────────────────────

    def _style_ax(self, ax, titulo: str):
        ax.set_facecolor(MPL_AX_BG)
        ax.set_title(titulo, color=MPL_TEXT, fontsize=10,
                     fontfamily="DejaVu Sans", fontweight="semibold", pad=7)
        for sp in ax.spines.values():
            sp.set_edgecolor(MPL_SPINE)
            sp.set_linewidth(0.8)
        ax.axis("off")

    # ── API pública ───────────────────────────────────────────────────────────

    @staticmethod
    def _to_rgb(img: np.ndarray):
        if img is None:
            return None
        if len(img.shape) == 2:
            return img
        if img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)

    def update_images(self, img_base: np.ndarray, img_preview: np.ndarray):
        """Refresca ambas columnas con las imágenes proxy actuales."""
        for ax, img, titulo in [
            (self._ax_base,    img_base,    "Imagen Base"),
            (self._ax_preview, img_preview, "Vista Previa"),
        ]:
            ax.clear()
            self._style_ax(ax, titulo)
            if img is not None:
                disp = self._to_rgb(img)
                cmap = "gray" if disp is not None and len(disp.shape) == 2 else None
                ax.imshow(disp, cmap=cmap, aspect="auto")
            else:
                ax.text(0.5, 0.5, "Sin imagen", color="#CCCCCC",
                        ha="center", va="center", transform=ax.transAxes,
                        fontsize=11)

        self._canvas.draw_idle()

    def update_titulo(self, titulo: str):
        self.title(f"Procesamiento — {titulo}")
        self._ax_preview.set_title("Vista Previa", color=MPL_TEXT, fontsize=10,
                                   fontfamily="DejaVu Sans", fontweight="semibold")


# ════════════════════════════════════════════════════════════════════════════
#  VENTANA DE HISTOGRAMA — Bajo demanda
# ════════════════════════════════════════════════════════════════════════════

class HistogramDialog(ctk.CTkToplevel):
    """
    Ventana modal que grafica el histograma de la imagen base actual.
    • Gris  → 1 gráfica con fill + estadísticas μ y σ.
    • Color → 3 gráficas apiladas (B, G, R) con sus colores canónicos.
    Abre solo al presionar el botón 📊 Histogramas.
    """

    def __init__(self, parent, img_base: np.ndarray):
        super().__init__(parent)
        self.title("📊  Histograma — Imagen Base")
        self.resizable(True, True)
        self.configure(fg_color=CLR_BG)
        self.grab_set()   # modal

        self._img = img_base
        self._is_color = (
            img_base is not None
            and len(img_base.shape) == 3
            and img_base.shape[2] == 3
        )

        if self._is_color:
            self.geometry("520x540")
        else:
            self.geometry("500x340")

        self._build()

    # ── Construcción ─────────────────────────────────────────────────────────

    def _build(self):
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=20, pady=(14, 6))

        ctk.CTkLabel(
            hdr, text="📊  Histograma · Imagen Base Actual",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            text_color=CLR_TEXT_MAIN,
        ).pack(side="left")

        card = ctk.CTkFrame(self, corner_radius=18, fg_color=CLR_PANEL)
        card.pack(fill="both", expand=True, padx=20, pady=(0, 6))

        n_rows  = 3 if self._is_color else 1
        fig_h   = 5.0 if self._is_color else 3.0

        fig = Figure(figsize=(5.0, fig_h), dpi=96)
        fig.patch.set_facecolor(MPL_FIG_BG)

        if self._is_color:
            self._plot_color(fig)
        else:
            self._plot_gray(fig)

        fig.tight_layout(pad=2.0)

        canvas = FigureCanvasTkAgg(fig, master=card)
        canvas.get_tk_widget().configure(bg=CLR_PANEL)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        canvas.draw()

        ctk.CTkButton(
            self, text="Cerrar", height=34, corner_radius=12,
            fg_color=CLR_BTN_DARK, hover_color=CLR_BTN_DK_HV,
            text_color="#DEDEDE",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            command=self.destroy,
        ).pack(pady=(0, 14))

    # ── Helpers matplotlib ────────────────────────────────────────────────────

    def _style_ax(self, ax, titulo: str):
        ax.set_facecolor(MPL_AX_BG)
        ax.set_title(titulo, color=MPL_TEXT, fontsize=9,
                     fontfamily="DejaVu Sans", fontweight="semibold", pad=5)
        for sp in ax.spines.values():
            sp.set_edgecolor(MPL_SPINE)
            sp.set_linewidth(0.8)
        ax.tick_params(colors="#AAAAAA", labelsize=6.5)
        ax.set_xlim(0, 256)
        ax.yaxis.set_visible(False)

    def _plot_gray(self, fig):
        ax = fig.add_subplot(1, 1, 1)
        self._style_ax(ax, "Distribución de Intensidad (Escala de Grises)")
        if self._img is not None:
            gray = (cv2.cvtColor(self._img, cv2.COLOR_BGR2GRAY)
                    if len(self._img.shape) == 3 else self._img)
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
            ax.fill_between(range(256), hist, color=CLR_ACCENT1, alpha=0.30)
            ax.plot(hist, color=CLR_ACCENT1, linewidth=1.5)
            ax.text(0.97, 0.95, f"μ = {gray.mean():.1f}   σ = {gray.std():.1f}",
                    transform=ax.transAxes, ha="right", va="top",
                    color=CLR_TEXT_SEC, fontsize=7.5)

    def _plot_color(self, fig):
        for row, (idx, (canal, color)) in enumerate(zip(range(3), CANALES_COLOR)):
            ax = fig.add_subplot(3, 1, row + 1)
            self._style_ax(ax, f"Canal {canal}")
            if self._img is not None:
                ch = self._img[:, :, idx]
                hist = cv2.calcHist([ch], [0], None, [256], [0, 256]).flatten()
                ax.fill_between(range(256), hist, color=color, alpha=0.25)
                ax.plot(hist, color=color, linewidth=1.3)
                ax.text(0.97, 0.88, f"μ = {ch.mean():.0f}",
                        transform=ax.transAxes, ha="right", va="top",
                        color=CLR_TEXT_SEC, fontsize=6.5)