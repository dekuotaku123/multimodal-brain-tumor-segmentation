"""Fixed, non-patient-specific region descriptions used as the TSA text input.

These are general MRI appearance definitions of the BraTS sub-regions (as in the
BraTS challenge papers, Menze et al. 2015 / Bakas et al. 2018). They contain no
patient information, are identical for every scan, and are NOT ground-truth
reports. Their role is a controlled test of whether semantic text embeddings
of the target classes, used as cross-attention keys/values, help segmentation
relative to an equal-capacity learned-token control.
"""

REGION_PROMPTS = {
    "WT": ("whole tumor: the complete abnormal region including peritumoral edema, necrosis, "
           "non-enhancing and enhancing tumor, seen as hyperintense signal on FLAIR and T2-weighted MRI."),
    "TC": ("tumor core: the bulk of the tumor excluding edema, comprising necrotic, non-enhancing "
           "and enhancing tumor parts, typically surgically resected."),
    "ET": ("enhancing tumor: regions of contrast enhancement that are hyperintense on post-contrast "
           "T1-weighted MRI compared with pre-contrast T1 and healthy white matter."),
}

TEXT_ENCODER = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
