"""Tests du choix de backend Qt."""

from a2m.ui.qt_platform import WSL_PLATFORM, default_qpa_platform, is_wsl

_WSL = "Linux version 6.6.114.1-microsoft-standard-WSL2 (root@...) #1 SMP"
_LINUX = "Linux version 6.8.0-45-generic (buildd@lcy02) #45-Ubuntu SMP"


def test_is_wsl() -> None:
    assert is_wsl(_WSL)
    assert not is_wsl(_LINUX)
    assert not is_wsl("")


def test_wsl_prefers_xcb_with_wayland_fallback() -> None:
    assert default_qpa_platform({}, _WSL) == WSL_PLATFORM


def test_native_linux_left_to_qt() -> None:
    assert default_qpa_platform({}, _LINUX) is None


def test_user_choice_is_respected() -> None:
    assert default_qpa_platform({"QT_QPA_PLATFORM": "wayland"}, _WSL) is None
