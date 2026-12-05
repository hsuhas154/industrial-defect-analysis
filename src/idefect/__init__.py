"""idefect: Industrial Surface Defect Analysis.

A reproducible comparison of classical computer vision (HOG, LBP and GLCM
features with six classifiers) and CNNs (five architectures, trained from
scratch and by transfer learning) on the NEU Surface Defect Database; a U-Net
that segments defects on KolektorSDD; a defect detector for DAGM 2007 and its
generalization study; and a Streamlit app and an HTTP API for the trained models.
"""

__version__ = "0.1.0"

# Canonical six NEU classes and the two-letter filename prefixes used by the
# flat NEU-CLS distribution.
NEU_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

NEU_PREFIX_TO_CLASS = {
    "Cr": "crazing",
    "In": "inclusion",
    "Pa": "patches",
    "PS": "pitted_surface",
    "RS": "rolled-in_scale",
    "Sc": "scratches",
}
