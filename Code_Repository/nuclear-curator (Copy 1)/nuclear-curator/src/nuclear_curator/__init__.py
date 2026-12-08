"""Nuclear segmentation curator."""
__version__ = "0.1.0"

# Lazy wrappers keep CLI imports lightweight.
def curate(*args, **kwargs):
    from .notebook import curate as start
    return start(*args, **kwargs)


def resume_curation(*args, **kwargs):
    from .notebook import resume_curation as resume
    return resume(*args, **kwargs)
