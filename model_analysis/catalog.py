"""Shared scenes and the primary tasks used for Hub selection."""

SCENES = ["多模态理解", "图像生成", "视频生成", "视觉感知", "3D生成"]
# Capture and deduplication follow the attachment's primary-task order.
TASKS = {
    **dict.fromkeys(["image-text-to-text", "visual-question-answering", "document-question-answering", "video-text-to-text", "visual-document-retrieval", "any-to-any", "image-to-text", "video-classification"], "多模态理解"),
    **dict.fromkeys(["text-to-image", "image-text-to-image", "image-to-image", "unconditional-image-generation"], "图像生成"),
    **dict.fromkeys(["image-text-to-video", "image-to-video", "text-to-video", "video-to-video"], "视频生成"),
    "text-to-3d": "3D生成", "image-to-3d": "3D生成",
    **dict.fromkeys(["object-detection", "zero-shot-object-detection", "image-classification", "zero-shot-image-classification", "image-segmentation", "keypoint-detection", "depth-estimation", "mask-generation", "image-feature-extraction"], "视觉感知"),
}
