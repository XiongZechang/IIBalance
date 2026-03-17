CREMAD_EMOTION_TO_ID = {
    "ANG": 0,
    "DIS": 1,
    "FEA": 2,
    "HAP": 3,
    "NEU": 4,
    "SAD": 5,
}

ID_TO_CREMAD_EMOTION = {idx: name for name, idx in CREMAD_EMOTION_TO_ID.items()}

SUPPORTED_VIDEO_EXTENSIONS = (".flv", ".mp4", ".avi", ".mov", ".mkv", ".webm")
