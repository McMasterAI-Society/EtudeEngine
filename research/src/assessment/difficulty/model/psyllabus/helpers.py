"""Helper copied verbatim from the authors' utils.py.

Source: https://github.com/PRamoneda/audio-difficulty/blob/3c680ceb0d9951cff72fba34065fc3a7ece1831a/utils.py
License: MIT, see LICENSE in this folder.
"""


def prediction2label(pred):
    """Convert ordinal predictions to class labels, e.g.

    [0.9, 0.1, 0.1, 0.1] -> 0
    [0.9, 0.9, 0.1, 0.1] -> 1
    [0.9, 0.9, 0.9, 0.1] -> 2
    etc.
    """
    return (pred > 0.5).cumprod(axis=1).sum(axis=1) - 1
