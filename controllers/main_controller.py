"""
main_controller.py — Controlador Principal  (v3 — Proxy + Canvas + ProcessingDialog)

Responsabilidades:
  • Gestionar el sistema de proxy (600px max) para todas las visualizaciones.
  • Controlar el ciclo de vida de ProcessingDialog (abrir / actualizar / cerrar).
  • Añadir / eliminar tarjetas en RightPanel al aplicar / deshacer pasos.
  • Aplicar la matemática en alta resolución solo al confirmar "Aplicar Paso".
  • Mantener debouncing de 300ms para los sliders.

NO modifica image_engine.py ni state_manager.py.
"""

import os
import cv2
import numpy as np
from tkinter import filedialog, messagebox

from core.image_engine import CATEGORIAS
from core.state_manager import StateManager
from ui.app_window import AppWindow
from ui.dialogs import ProcessingDialog, HistogramDialog

# ── Configuración de Proxy ────────────────────────────────────────────────────
PROXY_MAX_W = 600   # ancho máximo del proxy para visualizaciones


def _make_proxy(img: np.ndarray, max_w: int = PROXY_MAX_W) -> np.ndarray | None:
    """
    Genera una versión reducida de img con ancho máximo max_w,
    manteniendo la relación de aspecto. Devuelve None si img es None.
    """
    if img is None:
        return None
    h, w = img.shape[:2]
    if w <= max_w:
        return img.copy()
    scale  = max_w / w
    new_wh = (int(w * scale), int(h * scale))
    return cv2.resize(img, new_wh, interpolation=cv2.INTER_AREA)


class MainController:
    """Orquesta todos los eventos entre View y Model."""

    DEBOUNCE_MS = 300

    def __init__(self, view: AppWindow, state: StateManager):
        self._view  = view
        self._state = state

        self._debounce_id: str | None = None
        self._proc_dialog: ProcessingDialog | None = None   # ventana de procesamiento viva

        self._setup_callbacks()
        self._setup_categorias()

    # ── Inicialización ────────────────────────────────────────────────────────

    def _setup_callbacks(self):
        lp = self._view.left_panel
        lp.cb_cargar_principal  = self._on_cargar_principal
        lp.cb_cargar_secundaria = self._on_cargar_secundaria
        lp.cb_categoria_changed = self._on_categoria_changed
        lp.cb_tecnica_changed   = self._on_tecnica_changed
        lp.cb_slider_changed    = self._on_slider_changed
        lp.cb_aplicar           = self._on_aplicar
        lp.cb_deshacer          = self._on_deshacer
        lp.cb_reiniciar         = self._on_reiniciar
        lp.cb_ver_histogramas   = self._on_ver_histogramas
        lp.cb_exportar          = self._on_exportar

    def _setup_categorias(self):
        cats = list(CATEGORIAS.keys())
        self._view.left_panel.set_categorias(cats)
        if cats:
            self._on_categoria_changed(cats[0])

    # ── Gestión de la ProcessingDialog ───────────────────────────────────────

    def _dialog_is_alive(self) -> bool:
        """Devuelve True si la ventana de procesamiento existe y no fue cerrada."""
        return (
            self._proc_dialog is not None
            and self._proc_dialog.winfo_exists()
        )

    def _open_or_update_dialog(self):
        """Abre la ProcessingDialog si no existe; la actualiza si ya está abierta."""
        if not self._state.tiene_imagen:
            return

        cat    = self._view.left_panel.get_categoria()
        tecnica = self._view.left_panel.get_tecnica()
        titulo = f"{cat}  ›  {tecnica}"

        base_proxy    = _make_proxy(self._state.img_base)
        preview_proxy = _make_proxy(self._state.img_preview)

        if self._dialog_is_alive():
            self._proc_dialog.update_titulo(titulo)
            self._proc_dialog.update_images(base_proxy, preview_proxy)
        else:
            self._proc_dialog = ProcessingDialog(
                self._view, titulo, base_proxy, preview_proxy
            )

    def _close_dialog(self):
        if self._dialog_is_alive():
            self._proc_dialog.destroy()
        self._proc_dialog = None

    # ── Handlers de eventos ───────────────────────────────────────────────────

    def _on_cargar_principal(self):
        filepath = filedialog.askopenfilename(
            title="Seleccionar imagen principal",
            filetypes=[
                ("Imágenes", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("Todos", "*.*"),
            ],
        )
        if not filepath:
            return
        if not self._state.cargar_imagen_principal(filepath):
            messagebox.showerror("Error", f"No se pudo cargar:\n{filepath}")
            return

        nombre = os.path.basename(filepath)
        h, w   = self._state.img_original.shape[:2]
        self._view.left_panel.set_label_principal(f"✓  {nombre}\n{w} × {h} px")
        self._view.set_imagen_info(f"{nombre}  —  {w} × {h} px")
        self._view.set_status(f"Imagen cargada: {nombre}", "#22c55e")

        # Añadir tarjeta "Original" al lienzo con la imagen proxy
        self._view.right_panel.clear_gallery()
        self._view.right_panel.add_step_card(
            img_array=_make_proxy(self._state.img_original),
            titulo="Paso 0: Original",
        )

        self._close_dialog()

    def _on_cargar_secundaria(self):
        filepath = filedialog.askopenfilename(
            title="Seleccionar imagen secundaria",
            filetypes=[
                ("Imágenes", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("Todos", "*.*"),
            ],
        )
        if not filepath:
            return
        if not self._state.cargar_imagen_secundaria(filepath):
            messagebox.showerror("Error", f"No se pudo cargar:\n{filepath}")
            return
        nombre = os.path.basename(filepath)
        self._view.left_panel.set_label_secundaria(f"✓  {nombre}")
        self._view.set_status(f"Imagen secundaria cargada: {nombre}", "#f59e0b")

    def _on_categoria_changed(self, valor: str):
        tecnicas = list(CATEGORIAS.get(valor, {}).keys())
        self._view.left_panel.set_tecnicas(tecnicas)
        if tecnicas:
            self._on_tecnica_changed(tecnicas[0])

    def _on_tecnica_changed(self, valor: str):
        cat = self._view.left_panel.get_categoria()
        info = CATEGORIAS.get(cat, {}).get(valor, {})
        self._view.left_panel.build_sliders(info.get("params", []))
        self._trigger_debounce()

    def _on_slider_changed(self):
        self._trigger_debounce()

    # ── Debouncing ────────────────────────────────────────────────────────────

    def _trigger_debounce(self):
        if self._debounce_id is not None:
            self._view.after_cancel(self._debounce_id)
        self._debounce_id = self._view.after(self.DEBOUNCE_MS, self._compute_preview)

    # ── Procesamiento preview (solo proxy) ───────────────────────────────────

    def _compute_preview(self):
        self._debounce_id = None
        if not self._state.tiene_imagen:
            return

        cat     = self._view.left_panel.get_categoria()
        tecnica = self._view.left_panel.get_tecnica()
        info    = CATEGORIAS.get(cat, {}).get(tecnica)
        if info is None:
            return

        fn                 = info["fn"]
        params             = self._view.left_panel.get_parametros()
        necesita_secundaria = info.get("necesita_secundaria", False)

        # Trabajamos exclusivamente con proxies para velocidad
        base_proxy = _make_proxy(self._state.img_base)
        img2_proxy = _make_proxy(self._state.img_secundaria) if necesita_secundaria else None

        try:
            if necesita_secundaria:
                if img2_proxy is None:
                    self._view.set_status(
                        "⚠  Se necesita imagen secundaria para esta operación.", "#f59e0b"
                    )
                    return
                resultado = fn(base_proxy, img2_proxy, **params)
            else:
                resultado = fn(base_proxy, **params)
        except Exception as e:
            self._view.set_status(f"❌  Error en preview: {e}", "#ef4444")
            return

        # Normalizar a BGR 3 canales
        if isinstance(resultado, np.ndarray) and len(resultado.shape) == 2:
            resultado = cv2.cvtColor(resultado, cv2.COLOR_GRAY2BGR)

        self._state.set_preview(resultado)
        self._view.set_status(f"Preview: {cat}  ›  {tecnica}", "#9A8CFF")

        # Abrir o actualizar la ProcessingDialog
        self._open_or_update_dialog()

    # ── Aplicar paso (High-Res en background) ────────────────────────────────

    def _on_aplicar(self):
        if not self._state.tiene_imagen:
            messagebox.showwarning("Sin imagen", "Carga una imagen principal primero.")
            return

        cat     = self._view.left_panel.get_categoria()
        tecnica = self._view.left_panel.get_tecnica()
        info    = CATEGORIAS.get(cat, {}).get(tecnica)
        if info is None:
            return

        fn                 = info["fn"]
        params             = self._view.left_panel.get_parametros()
        necesita_secundaria = info.get("necesita_secundaria", False)

        # ── Matemática en ALTA RESOLUCIÓN ────────────────────────────────────
        try:
            if necesita_secundaria:
                if not self._state.tiene_secundaria:
                    messagebox.showwarning(
                        "Sin imagen secundaria",
                        "Esta operación requiere imagen secundaria."
                    )
                    return
                resultado_hires = fn(
                    self._state.img_base, self._state.img_secundaria, **params
                )
            else:
                resultado_hires = fn(self._state.img_base, **params)
        except Exception as e:
            messagebox.showerror("Error al aplicar técnica", str(e))
            return

        # Normalizar
        if isinstance(resultado_hires, np.ndarray) and len(resultado_hires.shape) == 2:
            resultado_hires = cv2.cvtColor(resultado_hires, cv2.COLOR_GRAY2BGR)

        # Guardar en el state (hi-res) y cerrar la ventana de procesamiento
        self._state.aplicar_paso(cat, tecnica, params, resultado_hires)
        self._close_dialog()

        # Añadir tarjeta al lienzo con la miniatura proxy del resultado
        paso_num = len(self._state.pipeline)
        self._view.right_panel.add_step_card(
            img_array=_make_proxy(resultado_hires),
            titulo=f"Paso {paso_num}: {tecnica}",
        )

        params_str = ", ".join(f"{k}={v:.2f}" for k, v in params.items()) if params else ""
        self._view.set_status(
            f"✅  Paso {paso_num} aplicado: {cat} › {tecnica}"
            + (f"  ({params_str})" if params_str else ""),
            "#22c55e",
        )

    # ── Deshacer ─────────────────────────────────────────────────────────────

    def _on_deshacer(self):
        if self._state.deshacer():
            self._view.right_panel.remove_last_card()
            self._close_dialog()
            self._view.set_status("↩  Último paso deshecho.", "#f59e0b")
        else:
            self._view.set_status("No hay pasos para deshacer.", "#7A7A7A")

    # ── Reiniciar ────────────────────────────────────────────────────────────

    def _on_reiniciar(self):
        self._state.reiniciar()
        self._close_dialog()

        # Reponer solo la tarjeta "Original"
        self._view.right_panel.clear_gallery()
        if self._state.tiene_imagen:
            self._view.right_panel.add_step_card(
                img_array=_make_proxy(self._state.img_original),
                titulo="Paso 0: Original",
            )

        self._view.set_status("🗑  Pipeline reiniciado.", "#f59e0b")

    # ── Histogramas (bajo demanda) ────────────────────────────────────────────

    def _on_ver_histogramas(self):
        if not self._state.tiene_imagen:
            messagebox.showwarning("Sin imagen", "Carga una imagen primero.")
            return
        dlg = HistogramDialog(self._view, self._state.img_base)
        dlg.focus()

    # ── Exportar ─────────────────────────────────────────────────────────────

    def _on_exportar(self):
        if not self._state.pipeline:
            messagebox.showwarning(
                "Sin pasos", "Aplica al menos un paso antes de exportar."
            )
            return
        directorio = filedialog.askdirectory(title="Seleccionar carpeta de salida")
        if not directorio:
            return
        try:
            ruta = self._state.exportar_reporte(directorio)
            messagebox.showinfo("Éxito", f"Reporte exportado:\n{ruta}")
            self._view.set_status(f"💾  Reporte exportado.", "#22c55e")
        except Exception as e:
            messagebox.showerror("Error al exportar", str(e))