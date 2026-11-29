"""LetterLens: an assistant for understanding German official letters (Behördenbriefe)."""

__version__ = "0.1.0"


def _offline_environment() -> None:
    # Runs at the first `import letterlens...`, before huggingface_hub / transformers are
    # imported: they read HF_HUB_OFFLINE once at import time.
    try:
        from letterlens.config import Settings  # noqa: PLC0415
        from letterlens.offline import apply_offline_environment  # noqa: PLC0415

        apply_offline_environment(Settings().offline_mode)
    except Exception:  # invalid settings are reported later, where they are used
        return


_offline_environment()
