"""
panels.py — Paneles de la Interfaz  (v3 — Canvas + Tarjetas)
Tema: Soft Light Dashboard · Light Mode

LeftPanel  : controles (sin cambios de lógica respecto a v2)
RightPanel : CTkScrollableFrame "lienzo en blanco" donde se agregan
             tarjetas visuales por cada paso del pipeline.
"""

import customtkinter as ctk
from PIL import Image
import cv2
import numpy as np

# ── Paleta Soft Light ────────────────────────────────────────────────────────
CLR_BG_APP     = "#E3E4E5"
CLR_PANEL      = "#F5F5F5"
CLR_WHITE      = "#FFFFFF"
CLR_TEXT_MAIN  = "#2B2B2B"
CLR_TEXT_SEC   = "#7A7A7A"
CLR_ACCENT     = "#9A8CFF"
CLR_ACCENT_DIM = "#C5BFFF"
CLR_BTN_DARK   = "#1E1E20"
CLR_BTN_DK_HV  = "#3A3A3E"
CLR_DANGER     = "#FF5A5A"
CLR_BORDER     = "#DEDEDE"
CLR_CARD       = "#FFFFFF"
CLR_CARD_HDR   = "#F0F0F2"   # header de tarjeta ligeramente gris


# ════════════════════════════════════════════════════════════════════════════
#  PANEL IZQUIERDO  (idéntico a v2 en estructura — solo se ajusta texto)
# ════════════════════════════════════════════════════════════════════════════

class LeftPanel(ctk.CTkScrollableFrame):
    """Panel de controles con efecto flotante."""

    PANEL_WIDTH = 308

    def __init__(self, parent):
        super().__init__(
            parent,
            width=self.PANEL_WIDTH,
            corner_radius=20,
            fg_color=CLR_PANEL,
            scrollbar_button_color=CLR_BORDER,
            scrollbar_button_hover_color=CLR_ACCENT_DIM,
        )
        self.configure(width=self.PANEL_WIDTH)

        # Callbacks — asignados por el Controller
        self.cb_cargar_principal  = None
        self.cb_cargar_secundaria = None
        self.cb_categoria_changed = None
        self.cb_tecnica_changed   = None
        self.cb_slider_changed    = None
        self.cb_aplicar           = None
        self.cb_deshacer          = None
        self.cb_ver_histogramas   = None
        self.cb_exportar          = None
        self.cb_reiniciar         = None

        self._slider_vars: dict = {}
        self._build()

    # ── Construcción ─────────────────────────────────────────────────────────

    def _build(self):
        # ── Cargar imágenes ──────────────────────────────────────────────────
        self._section("📂  Cargar Imágenes")

        self.btn_cargar_principal = ctk.CTkButton(
            self, text="Imagen Principal", height=38, corner_radius=12,
            fg_color=CLR_BTN_DARK, hover_color=CLR_BTN_DK_HV,
            text_color="#DEDEDE",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            command=lambda: self._call(self.cb_cargar_principal),
        )
        self.btn_cargar_principal.pack(fill="x", padx=12, pady=(4, 2))

        self.lbl_principal = ctk.CTkLabel(
            self, text="Ninguna imagen seleccionada",
            font=ctk.CTkFont(family="Segoe UI", size=10),
            text_color=CLR_TEXT_SEC, wraplength=260, justify="left", anchor="w",
        )
        self.lbl_principal.pack(fill="x", padx=16, pady=(0, 4))

        self.btn_cargar_secundaria = ctk.CTkButton(
            self, text="+ Imagen Secundaria  (Ops. lógicas)", height=34,
            corner_radius=12, fg_color=CLR_WHITE, hover_color=CLR_ACCENT_DIM,
            text_color=CLR_TEXT_MAIN, border_width=1, border_color=CLR_BORDER,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            command=lambda: self._call(self.cb_cargar_secundaria),
        )
        self.btn_cargar_secundaria.pack(fill="x", padx=12, pady=(2, 2))

        self.lbl_secundaria = ctk.CTkLabel(
            self, text="Sin imagen secundaria",
            font=ctk.CTkFont(family="Segoe UI", size=10),
            text_color=CLR_TEXT_SEC, wraplength=260, justify="left", anchor="w",
        )
        self.lbl_secundaria.pack(fill="x", padx=16, pady=(0, 4))

        # ── Técnica ──────────────────────────────────────────────────────────
        self._divider()
        self._section("🔧  Técnica de Procesamiento")

        ctk.CTkLabel(self, text="Categoría",
                     font=ctk.CTkFont(family="Segoe UI", size=11),
                     text_color=CLR_TEXT_SEC, anchor="w",
                     ).pack(fill="x", padx=16, pady=(4, 0))

        _combo_kw = dict(
            state="readonly", height=34, corner_radius=10,
            fg_color=CLR_WHITE, border_color=CLR_BORDER, border_width=1,
            button_color=CLR_BORDER, button_hover_color=CLR_ACCENT_DIM,
            dropdown_fg_color=CLR_WHITE, dropdown_text_color=CLR_TEXT_MAIN,
            dropdown_hover_color=CLR_ACCENT_DIM, text_color=CLR_TEXT_MAIN,
            font=ctk.CTkFont(family="Segoe UI", size=12),
        )

        self.combo_categoria = ctk.CTkComboBox(
            self, values=[], **_combo_kw,
            command=lambda v: self._call(self.cb_categoria_changed, v),
        )
        self.combo_categoria.pack(fill="x", padx=12, pady=(2, 8))

        ctk.CTkLabel(self, text="Técnica",
                     font=ctk.CTkFont(family="Segoe UI", size=11),
                     text_color=CLR_TEXT_SEC, anchor="w",
                     ).pack(fill="x", padx=16, pady=(0, 0))

        self.combo_tecnica = ctk.CTkComboBox(
            self, values=[], **_combo_kw,
            command=lambda v: self._call(self.cb_tecnica_changed, v),
        )
        self.combo_tecnica.pack(fill="x", padx=12, pady=(2, 8))

        # ── Parámetros ───────────────────────────────────────────────────────
        self._divider()
        self._section("⚙️  Parámetros")
        self.frame_sliders = ctk.CTkFrame(self, fg_color="transparent")
        self.frame_sliders.pack(fill="x", padx=4)

        # ── Acciones ─────────────────────────────────────────────────────────
        self._divider()
        self._section("▶  Acciones")

        self.btn_aplicar = ctk.CTkButton(
            self, text="✅   Aplicar Paso", height=42, corner_radius=14,
            fg_color=CLR_BTN_DARK, hover_color=CLR_BTN_DK_HV,
            text_color="#DEDEDE",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            command=lambda: self._call(self.cb_aplicar),
        )
        self.btn_aplicar.pack(fill="x", padx=12, pady=(4, 6))

        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(0, 4))
        row.columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            row, text="↩  Deshacer", height=34, corner_radius=12,
            fg_color=CLR_WHITE, hover_color=CLR_ACCENT_DIM,
            text_color=CLR_TEXT_MAIN, border_width=1, border_color=CLR_BORDER,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            command=lambda: self._call(self.cb_deshacer),
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            row, text="🗑  Reiniciar", height=34, corner_radius=12,
            fg_color=CLR_WHITE, hover_color="#FFD6D6",
            text_color=CLR_DANGER, border_width=1, border_color="#FFBDBD",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            command=lambda: self._call(self.cb_reiniciar),
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        row2 = ctk.CTkFrame(self, fg_color="transparent")
        row2.pack(fill="x", padx=12, pady=(0, 8))
        row2.columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            row2, text="📊  Histogramas", height=34, corner_radius=12,
            fg_color=CLR_WHITE, hover_color=CLR_ACCENT_DIM,
            text_color=CLR_TEXT_MAIN, border_width=1, border_color=CLR_BORDER,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            command=lambda: self._call(self.cb_ver_histogramas),
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            row2, text="💾  Exportar", height=34, corner_radius=12,
            fg_color=CLR_WHITE, hover_color=CLR_ACCENT_DIM,
            text_color=CLR_TEXT_MAIN, border_width=1, border_color=CLR_BORDER,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            command=lambda: self._call(self.cb_exportar),
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

    # ── Helpers layout ────────────────────────────────────────────────────────

    def _section(self, texto: str):
        ctk.CTkLabel(
            self, text=texto,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            text_color=CLR_TEXT_MAIN, anchor="w",
        ).pack(fill="x", padx=16, pady=(10, 4))

    def _divider(self):
        ctk.CTkFrame(self, height=1, corner_radius=0, fg_color=CLR_BORDER
                     ).pack(fill="x", padx=16, pady=6)

    def _call(self, cb, *args):
        if cb is not None:
            cb(*args)

    # ── API pública ───────────────────────────────────────────────────────────

    def set_categorias(self, cats: list):
        self.combo_categoria.configure(values=cats)
        if cats:
            self.combo_categoria.set(cats[0])

    def set_tecnicas(self, tecnicas: list):
        self.combo_tecnica.configure(values=tecnicas)
        if tecnicas:
            self.combo_tecnica.set(tecnicas[0])

    def get_categoria(self) -> str:
        return self.combo_categoria.get()

    def get_tecnica(self) -> str:
        return self.combo_tecnica.get()

    def get_parametros(self) -> dict:
        return {name: var.get() for name, var in self._slider_vars.items()}

    def build_sliders(self, params: list):
        """Reconstruye sliders dinámicamente."""
        for w in self.frame_sliders.winfo_children():
            w.destroy()
        self._slider_vars.clear()

        if not params:
            ctk.CTkLabel(
                self.frame_sliders,
                text="Sin parámetros ajustables.",
                font=ctk.CTkFont(family="Segoe UI", size=10),
                text_color=CLR_TEXT_SEC, anchor="w",
            ).pack(fill="x", padx=12, pady=6)
            return

        for (nombre, min_v, max_v, default) in params:
            var = ctk.DoubleVar(value=default)
            self._slider_vars[nombre] = var

            row = ctk.CTkFrame(self.frame_sliders, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=(6, 0))

            ctk.CTkLabel(
                row, text=nombre,
                font=ctk.CTkFont(family="Segoe UI", size=11),
                text_color=CLR_TEXT_MAIN, anchor="w",
            ).pack(side="left")

            val_lbl = ctk.CTkLabel(
                row, text=f"{default:.2f}",
                font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
                text_color=CLR_ACCENT, anchor="e", width=52,
            )
            val_lbl.pack(side="right")

            slider = ctk.CTkSlider(
                self.frame_sliders, from_=min_v, to=max_v,
                variable=var, height=16, corner_radius=8,
                button_color=CLR_ACCENT, button_hover_color="#7B6EE0",
                progress_color=CLR_ACCENT, fg_color=CLR_BORDER,
                command=lambda v, lbl=val_lbl, n=nombre: (
                    lbl.configure(text=f"{float(v):.2f}"),
                    self._call(self.cb_slider_changed),
                ),
            )
            slider.pack(fill="x", padx=12, pady=(2, 4))

    def set_label_principal(self, texto: str):
        self.lbl_principal.configure(text=texto)

    def set_label_secundaria(self, texto: str):
        self.lbl_secundaria.configure(text=texto)


# ════════════════════════════════════════════════════════════════════════════
#  PANEL DERECHO — Lienzo / Workspace con tarjetas de pasos  (v4 — GC-safe)
# ════════════════════════════════════════════════════════════════════════════

_THUMB_W   = 200   # ancho de miniatura en px
_THUMB_H   = 148   # alto de miniatura en px
_COLS      = 2     # columnas de la galería
CLR_CARD     = "#FFFFFF"
CLR_CARD_HDR = "#F0F0F2"


def _to_ctk_image(img: np.ndarray, w: int = _THUMB_W, h: int = _THUMB_H) -> ctk.CTkImage:
    """
    Conversión segura ndarray → CTkImage.
    Ruta: BGR/gray numpy → RGB PIL → CTkImage.
    No levanta excepciones; devuelve un placeholder gris si img es None.
    """
    if img is None:
        pil = Image.fromarray(np.full((h, w, 3), 210, dtype=np.uint8))
    else:
        try:
            if len(img.shape) == 2:                        # escala de grises
                rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[2] == 4:                        # BGRA
                rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
            else:                                          # BGR normal
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            pil = pil.resize((w, h), Image.LANCZOS)
        except Exception:
            pil = Image.fromarray(np.full((h, w, 3), 210, dtype=np.uint8))

    return ctk.CTkImage(light_image=pil, dark_image=pil, size=(w, h))


class RightPanel(ctk.CTkFrame):
    """
    Lienzo visual del pipeline.

    Cada llamada a add_step_card() crea una tarjeta (CTkFrame) dentro de un
    CTkScrollableFrame y la ubica con grid() en una galería de 2 columnas.

    Correcciones GC implementadas:
      • self._image_cache  — lista persistente de CTkImage (evita destrucción por GC).
      • self._cards        — lista de CTkFrame (tarjetas activas).
      • self._card_count   — contador de posición grid.
    """

    def __init__(self, parent):
        super().__init__(parent, corner_radius=20, fg_color=CLR_PANEL)

        # ── Estado interno — DEBEN vivir en self para sobrevivir al GC ───────
        self._image_cache: list[ctk.CTkImage] = []   # ← Anti-GC cache
        self._cards:       list[ctk.CTkFrame]  = []
        self._card_count:  int = 0

        # ── Encabezado del lienzo ─────────────────────────────────────────────
        top = ctk.CTkFrame(self, fg_color="transparent", height=42)
        top.pack(fill="x", padx=16, pady=(12, 0))
        top.pack_propagate(False)

        ctk.CTkLabel(
            top, text="Pipeline Visual",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            text_color=CLR_TEXT_MAIN,
        ).pack(side="left", pady=8)

        self._lbl_count = ctk.CTkLabel(
            top, text="0 pasos",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color=CLR_TEXT_SEC,
        )
        self._lbl_count.pack(side="right", pady=8)

        ctk.CTkFrame(self, height=1, fg_color=CLR_BORDER
                     ).pack(fill="x", padx=16, pady=(4, 0))

        # ── Área scrollable (scroll VERTICAL — compatible con grid interno) ───
        self._scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            scrollbar_button_color=CLR_BORDER,
            scrollbar_button_hover_color=CLR_ACCENT_DIM,
        )
        self._scroll.pack(fill="both", expand=True, padx=10, pady=10)

        # Configurar 2 columnas de peso igual para el grid interno
        self._scroll.columnconfigure(0, weight=1)
        self._scroll.columnconfigure(1, weight=1)

        # ── Placeholder ───────────────────────────────────────────────────────
        self._placeholder = ctk.CTkLabel(
            self._scroll,
            text=(
                "🖼   Carga una imagen para comenzar.\n\n"
                "Cada paso del pipeline aparecerá\n"
                "aquí como una tarjeta visual."
            ),
            font=ctk.CTkFont(family="Segoe UI", size=13),
            text_color="#C0C0C5",
            justify="center",
        )
        # El placeholder ocupa ambas columnas para centrarse
        self._placeholder.grid(row=0, column=0, columnspan=2, pady=80)

    # ── Construcción de una tarjeta ───────────────────────────────────────────

    def _build_card(self, titulo: str, ctk_img: ctk.CTkImage) -> ctk.CTkFrame:
        """
        Crea el widget CTkFrame de una tarjeta con su miniatura y etiqueta.
        La CTkImage ya está guardada en _image_cache antes de llamar aquí.
        """
        card = ctk.CTkFrame(
            self._scroll,
            corner_radius=15,
            fg_color=CLR_CARD,
            border_width=1,
            border_color=CLR_BORDER,
        )

        # Header de la tarjeta
        hdr = ctk.CTkFrame(card, corner_radius=0, fg_color=CLR_CARD_HDR, height=28)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        # Pill con número de paso
        num = self._card_count   # capturado antes de incrementar
        pill = ctk.CTkFrame(hdr, corner_radius=7, fg_color=CLR_ACCENT,
                            width=26, height=16)
        pill.pack(side="left", padx=(8, 6), pady=6)
        pill.pack_propagate(False)
        ctk.CTkLabel(
            pill, text=str(num),
            font=ctk.CTkFont(family="Segoe UI", size=8, weight="bold"),
            text_color=CLR_WHITE,
        ).place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(
            hdr, text=titulo,
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            text_color=CLR_TEXT_MAIN, anchor="w",
        ).pack(side="left", pady=4)

        # Miniatura — usa la CTkImage ya anclada en _image_cache
        img_lbl = ctk.CTkLabel(card, image=ctk_img, text="")
        img_lbl.pack(padx=8, pady=(6, 4))

        # Subtítulo breve debajo de la imagen
        ctk.CTkLabel(
            card, text=titulo,
            font=ctk.CTkFont(family="Segoe UI", size=9),
            text_color=CLR_TEXT_SEC,
            wraplength=_THUMB_W,
        ).pack(padx=8, pady=(0, 8))

        return card

    # ── API pública ───────────────────────────────────────────────────────────

    def add_step_card(self, img_array: np.ndarray, titulo: str):
        """
        Convierte img_array → CTkImage, lo guarda en _image_cache (anti-GC),
        crea la tarjeta y la coloca con grid() en la galería de 2 columnas.

        Parámetros
        ----------
        img_array : np.ndarray  imagen en formato OpenCV (BGR o gris)
        titulo    : str         etiqueta del paso, p.ej. "Paso 1: Grises"
        """
        # 1. Ocultar placeholder si aún está visible
        self._placeholder.grid_remove()

        # 2. Convertir imagen y ANCLARLA en la caché persistente (anti-GC)
        ctk_img = _to_ctk_image(img_array, _THUMB_W, _THUMB_H)
        self._image_cache.append(ctk_img)          # ← clave anti-GC

        # 3. Construir la tarjeta
        card = self._build_card(titulo, ctk_img)

        # 4. Ubicar con grid() en galería de 2 columnas
        row = self._card_count // _COLS
        col = self._card_count %  _COLS
        card.grid(row=row, column=col, padx=10, pady=10, sticky="nsew")

        # 5. Registrar y actualizar estado
        self._cards.append(card)
        self._card_count += 1
        self._lbl_count.configure(text=f"{self._card_count} paso(s)")

        # 6. Scroll al fondo para mostrar la tarjeta recién añadida
        self._scroll.after(
            60,
            lambda: self._scroll._parent_canvas.yview_moveto(1.0)
        )

    def remove_last_card(self):
        """Elimina la última tarjeta y su imagen de la caché (deshacer)."""
        if not self._cards:
            return
        self._cards[-1].destroy()
        self._cards.pop()
        if self._image_cache:
            self._image_cache.pop()
        self._card_count -= 1
        self._lbl_count.configure(text=f"{self._card_count} paso(s)")
        if self._card_count == 0:
            self._placeholder.grid(row=0, column=0, columnspan=2, pady=80)

    def clear_gallery(self):
        """Destruye todas las tarjetas, vacía la caché y reinicia el contador."""
        for card in self._cards:
            card.destroy()
        self._cards.clear()
        self._image_cache.clear()
        self._card_count = 0
        self._lbl_count.configure(text="0 pasos")
        self._placeholder.grid(row=0, column=0, columnspan=2, pady=80)

    # Alias de compatibilidad por si algo llama a clear_cards
    def clear_cards(self):
        self.clear_gallery()

    def add_card(self, numero: int, titulo: str, img: np.ndarray):
        """Alias de compatibilidad con el controlador anterior."""
        self.add_step_card(img, titulo)