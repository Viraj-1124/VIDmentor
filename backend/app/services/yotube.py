import re

from urllib.parse import urlparse,parse_qs

YOUTUBE_HOSTS = [
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com"
]

def extract_video_id(url: str) -> str:
    parsed = urlparse(url.strip())

    if parsed.scheme not in {"http","https"}:
        raise ValueError("Invalid URL scheme")

    host = (parsed.hostname or "").lower()

    if host not in YOUTUBE_HOSTS:
        raise ValueError("Only YouTube URLs are supported")

    video_id = None

    if host in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/")[0]

    elif parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [None])[0]

    else:
        parts = parsed.path.strip("/").split("/")

        if len(parts) >= 2 and parts[0] in {"shorts","embed","live"}:
            video_id = parts[1]

    if not video_id or not re.fullmatch(
        r"[A-Za-z0-9_-]{11}",
        video_id
    ):
        raise ValueError("Invalid YouTube video ID")
    
    return video_id

def canonicalize_youtube_url(url: str)-> tuple[str, str]:
    video_id = extract_video_id(url)

    canonical_url = (
        f"https://www.youtube.com/watch?v={video_id}"
    )

    return video_id, canonical_url