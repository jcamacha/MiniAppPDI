"""
app_window.py — Ventana Principal del Laboratorio PDI
Tema: Soft Light Dashboard — Modo Claro, Paneles Flotantes, Tipografía Segoe UI.
"""

import customtkinter as ctk
from ui.panels import LeftPanel, RightPanel

# ── Paleta Global Soft Light ─────────────────────────────────────────────────
CLR_BG_APP    = "#E3E4E5"   # Fondo base app
CLR_HEADER    = "#ECECED"   # Header / status bar
CLR_TEXT_MAIN = "#2B2B2B"   # Texto principal carbón
CLR_TEXT_SEC  = "#7A7A7A"   # Texto secundario gris medio


class AppWindow(ctk.CTk):
    """Ventana raíz. Solo define layout y tema; la lógica vive en el Controller."""

    def __init__(self):
        super().__init__()

        # Forzar Light Mode al inicio
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")

        self.title("PDI Lab — Laboratorio Multipropósito de Procesamiento Digital de Imágenes")
        self.geometry("1440x880")
        self.minsize(1150, 720)
        self.configure(fg_color=CLR_BG_APP)

        self._build_header()
        self._build_body()
        self._build_statusbar()

    # ── Header ───────────────────────────────────────────────────────────────

    def _build_header(self):
        header = ctk.CTkFrame(
            self, height=58, corner_radius=0,
            fg_color=CLR_HEADER,
        )
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        ctk.CTkLabel(
            header,
            text="  🔬   PDI Lab",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color=CLR_TEXT_MAIN,
        ).pack(side="left", padx=20, pady=10)

        # Separador vertical
        ctk.CTkFrame(header, width=1, height=28, fg_color="#D0D0D0").pack(
            side="left", padx=8, pady=15
        )

        ctk.CTkLabel(
            header,
            text="Laboratorio Multipropósito de Procesamiento Digital de Imágenes",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color=CLR_TEXT_SEC,
        ).pack(side="left", padx=8)

        self._lbl_imagen = ctk.CTkLabel(
            header,
            text="Sin imagen cargada",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color=CLR_TEXT_SEC,
        )
        self._lbl_imagen.pack(side="right", padx=20)

    # ── Body ─────────────────────────────────────────────────────────────────

    def _build_body(self):
        body = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=15, pady=12)

        self.left_panel = LeftPanel(body)
        self.left_panel.pack(side="left", fill="y", padx=(0, 12))

        self.right_panel = RightPanel(body)
        self.right_panel.pack(side="left", fill="both", expand=True)

    # ── Status bar ───────────────────────────────────────────────────────────

    def _build_statusbar(self):
        bar = ctk.CTkFrame(
            self, height=30, corner_radius=0,
            fg_color=CLR_HEADER,
        )
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)

        self._lbl_status = ctk.CTkLabel(
            bar, text="  Listo.",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color=CLR_TEXT_SEC,
            anchor="w",
        )
        self._lbl_status.pack(side="left", padx=10)

        ctk.CTkLabel(
            bar, text="PDI Lab v2.0  ",
            font=ctk.CTkFont(family="Segoe UI", size=10),
            text_color=CLR_TEXT_SEC,
        ).pack(side="right")

    # ── API pública ───────────────────────────────────────────────────────────

    def set_status(self, mensaje: str, color: str = CLR_TEXT_SEC):
        self._lbl_status.configure(text=f"  {mensaje}", text_color=color)

    def set_imagen_info(self, info: str):
        self._lbl_imagen.configure(text=info)