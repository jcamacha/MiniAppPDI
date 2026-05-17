"""
main.py — Entry Point del Laboratorio PDI
Inicializa Model, View y Controller en orden correcto.
"""

from ui.app_window import AppWindow
from core.state_manager import StateManager
from controllers.main_controller import MainController


def main():
    state = StateManager()
    view = AppWindow()
    _controller = MainController(view, state)
    view.mainloop()


if __name__ == "__main__":
    main()
