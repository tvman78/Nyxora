"""Nyxora audio engine: separation, cleanup and creative processing."""

__version__ = "0.1.5"
APP_NAME = "Nyxora"


def _add_quality_pack_path() -> None:
    """Make the on-demand Quality Pack (installed outside the app folder) importable."""
    import site

    from .config import paths

    sp = paths.qp_site
    sp.mkdir(parents=True, exist_ok=True)
    if str(sp) not in __import__("sys").path:
        site.addsitedir(str(sp))


try:
    _add_quality_pack_path()
except OSError:
    pass
