"""napari-particle-tracker: puncta detection, tracking and manual track curation in napari."""

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("napari-particle-tracker")
except PackageNotFoundError:  # running from a source checkout that is not installed
    __version__ = "unknown"
