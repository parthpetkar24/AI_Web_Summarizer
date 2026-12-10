# Libraries

import os
import re
import json
import argparse
import requests

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from groq import Groq


# Import API key from Environment variables

def load_key() -> str:
    load_dotenv()
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise SystemExit("Set appropriate GROQ_API_KEY in .env")
    return key

# Webpage cleaner
def fetch_clean(url: str, timeout: int = 20) -> tuple[str, str]:
    r = requests.get(
        url,
        timeout=timeout,
        headers={
            "User-Agent": "Mozilla/5.0 (Summarizer)",
            "Accept-Language": "en",
        },
    )
    r.raise_for_status()

    soup = BeautifulSoup(r.text, "html.parser")

    title = (
        (soup.title.string or "").strip()
        if soup.title
        else ""
    )

    # Remove non-readable tags
    for tag in soup([
        "script",
        "noscript",
        "header",
        "footer",
        "nav",
        "aside",
        "form",
        "svg",
        "img",
        "video",
        "audio",
        "iframe",
        "canvas",
    ]):
        tag.decompose()

    # Collect meaningful information
    parts = []
    for t in soup.find_all([
        "h1",
        "h2",
        "h3",
        "p",
        "li",
        "blockquote",
    ]):
        txt = t.get_text(" ", strip=True)

        if txt and len(txt.split()) >= 3:
            parts.append(txt)

    text = re.sub(
        r"\s+",
        " ",
        "\n".join(parts)
    ).strip()

    if not text:
        raise SystemExit("Could not extract readable text")

    return title, text


# Convert to smaller chunks
def chunks(
    s: str,
    n: int = 12000,
    overlap: int = 400
):
    if len(s) <= n:
        yield s
        return
    i = 0
    while i < len(s):
        seg = s[i:i + n]
        j = seg.rfind("\n")
        if j > n * 0.6:
            seg = seg[:j]
        yield seg
        i += max(1, len(seg) - overlap)


# Model
def make_model():
    return Groq(api_key=load_key())

# Parse JSON returned by model
def parse_json(s: str) -> dict:
    try:
        return json.loads(s)
    except Exception:
        m = re.search(
            r"```json\s*(\{.*?\})\s*```",
            s,
            re.S,
        )
        if not m:
            # Try extracting any JSON object
            m = re.search(
                r"(\{.*\})",
                s,
                re.S,
            )
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                pass
        return {
            "abstract": s.strip(),
            "bullets": [],
        }


# Summarize a block
def summarize_block(
    client,
    text: str,
    bullets: int = 6,
    max_words: int = 100,
    model_name: str = "openai/gpt-oss-120b",
) -> dict:
    prompt = (
        "You are a precise, neutral summarizer.\n"
        "Return STRICT JSON only.\n"
        "Do not use Markdown.\n"
        "Do not include explanations outside the JSON.\n\n"

        "Required JSON structure:\n"

        f'{{'
        f'"abstract":"maximum {max_words} words",'
        f'"bullets":["up to {bullets} key points"]'
        f'}}\n\n'

        f"CONTENT:\n{text[:16000]}"
    )

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise and neutral "
                    "webpage summarization assistant."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0.2,
    )
    out = response.choices[0].message.content or ""
    return parse_json(out)


# Summarize URL

def summarize_url(
    url: str,
    model_name: str = "openai/gpt-oss-120b",
    bullets: int = 6,
    max_words: int = 100,
) -> dict:

    title, text = fetch_clean(url)

    client = make_model()

    # Summarize individual chunks

    sect = [
        summarize_block(
            client,
            c,
            bullets=min(7, bullets),
            max_words=min(220, max_words),
            model_name=model_name,
        )
        for c in chunks(text)
    ]

    # Merge chunk abstracts

    merged_abs = " ".join(
        s.get("abstract", "")
        for s in sect
    )[:20000]

    # Merge chunk bullets

    merged_bul = sum(
        (
            s.get("bullets", [])
            for s in sect
        ),
        [],
    )[:bullets]

    # Final summarization

    final = summarize_block(
        client,
        merged_abs,
        bullets=bullets,
        max_words=max_words,
        model_name=model_name,
    )

    final.setdefault(
        "abstract",
        merged_abs[:max_words * 8],
    )

    final["bullets"] = (
        final.get("bullets", [])
        or merged_bul
    )

    final["title"] = title
    final["url"] = url

    return final


# Main

def main():

    p = argparse.ArgumentParser(
        description="AI Web Page Summarizer (Groq + bs4)"
    )

    p.add_argument(
        "--url",
        required=True,
    )

    p.add_argument(
        "--model",
        default="openai/gpt-oss-120b",
    )

    p.add_argument(
        "--bullets",
        type=int,
        default=6,
    )

    p.add_argument(
        "--max-words",
        type=int,
        default=180,
    )

    a = p.parse_args()

    try:

        res = summarize_url(
            a.url,
            a.model,
            a.bullets,
            a.max_words,
        )

        print(
            json.dumps(
                res,
                ensure_ascii=False,
                indent=2,
            )
        )

    except requests.HTTPError as e:

        raise SystemExit(
            f"HTTP "
            f"{e.response.status_code if e.response else ''}: "
            f"{e}"
        )

    except Exception as e:

        raise SystemExit(
            f"{type(e).__name__}: {e}"
        )


if __name__ == "__main__":
    main()

