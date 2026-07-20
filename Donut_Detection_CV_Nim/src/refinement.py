# Legacy src/refinement.py facade
from donut_detection.refinement import remove_small_objects_preserve_holes, separate_touching_blobs, refine_mask
from donut_detection.config import SegmentationConfig, MorphologyConfig

def remove_small_objects(mask, min_area=1500):
    return remove_small_objects_preserve_holes(mask, min_area=min_area)

def separate_touching(mask):
    return separate_touching_blobs(mask)

def smooth(mask):
    return mask

def refine(mask):
    seg_cfg = SegmentationConfig(min_object_area=1000)
    morph_cfg = MorphologyConfig()
    return refine_mask(mask, seg_cfg, morph_cfg)