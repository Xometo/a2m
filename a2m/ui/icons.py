"""Icônes vectorielles au trait, recolorées selon le thème."""

from PyQt6.QtCore import QByteArray, QRectF, Qt
from PyQt6.QtGui import QGuiApplication, QIcon, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer

# Tracés SVG (viewBox 24×24), dessinés au trait.
ICON_PATHS: dict[str, str] = {
    "dashboard": "M3 3h7v9H3zM14 3h7v5h-7zM14 12h7v9h-7zM3 16h7v5H3z",
    "live": "M2 12h4l3-8 4 16 3-8h6",
    "record": "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
    "sessions": "M4 6h16M4 12h16M4 18h10",
    "training": "M4 20V12M10 20V5M16 20v-9M2 20h20",
    "prediction": (
        "M7 11V6a1.5 1.5 0 0 1 3 0v5M10 10V4.5a1.5 1.5 0 0 1 3 0V10M13 10V6a1.5 1.5 0 0 1 3 0v5"
        "M16 11V9a1.5 1.5 0 0 1 3 0v5a7 7 0 0 1-7 7h-1a7 7 0 0 1-6-3.5L3.5 14A1.5 1.5 0 0 1 6 "
        "12.5L7 14"
    ),
    "mapping": "M4 7h10M4 17h6M14 4v6M10 14v6M14 7h6M10 17h10",
    "export": "M8 7l-5 5 5 5M16 7l5 5-5 5M14 4l-4 16",
    "settings": (
        "M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1"
        "M17 17l2.1 2.1M4.9 19.1L7 17M17 7l2.1-2.1"
    ),
    "sun": (
        "M12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4"
        "M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"
    ),
    "moon": "M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z",
    "logo": "M3 12h4l2.5-6 4 12 3-9 1.5 3H21",
}


def _svg(path: str, color: str, stroke_width: float) -> bytes:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" '
        f'stroke-linejoin="round"><path d="{path}"/></svg>'
    ).encode()


def render_pixmap(name: str, color: str, size: int = 18, stroke_width: float = 1.8) -> QPixmap:
    """Rend l'icône `name` dans la couleur donnée, nette sur les écrans haute densité."""
    app = QGuiApplication.instance()
    ratio = app.devicePixelRatio() if isinstance(app, QGuiApplication) else 1.0
    pixmap = QPixmap(int(size * ratio), int(size * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(_svg(ICON_PATHS[name], color, stroke_width)))
    painter = QPainter(pixmap)
    renderer.render(painter, QRectF(0, 0, size, size))
    painter.end()
    return pixmap


def make_icon(name: str, color: str, checked_color: str | None = None, size: int = 18) -> QIcon:
    """Crée une QIcon ; `checked_color` colore l'état coché (bouton de navigation actif)."""
    icon = QIcon()
    icon.addPixmap(render_pixmap(name, color, size), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(
        render_pixmap(name, checked_color or color, size), QIcon.Mode.Normal, QIcon.State.On
    )
    return icon
