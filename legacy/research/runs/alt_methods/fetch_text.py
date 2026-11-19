"""Print the full text of a paper, in slices. Standard library only; writes nothing to disk.

Usage: python3 -I fetch_text.py <arxiv id | URL> [start_char] [n_chars]
  arXiv ids try the arXiv HTML full text, then ar5iv, then the abstract page (last resort, says so).
  Other URLs: HTML pages are converted to text. PDFs cannot be read here: use WebFetch on the PDF URL.
"""
import html
import re
import sys
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (paper reader for a student research project)"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
        return r.headers.get("Content-Type", ""), r.read()


def to_text(raw):
    t = raw.decode("utf-8", "replace")
    t = re.sub(r"(?is)<(script|style|nav|footer|button|svg)\b[^>]*>.*?</\1>", " ", t)
    t = re.sub(r'(?is)<math\b[^>]*alttext="([^"]*)"[^>]*>.*?</math>', r" \1 ", t)   # keep formulas as LaTeX
    t = re.sub(r"(?i)</t[dh]>", " | ", t)
    t = re.sub(r"(?i)<(br|/p|/div|/h\d|/li|/tr|/figcaption|/table|/section|/caption)\b[^>]*>", "\n", t)
    t = re.sub(r"(?i)<h(\d)\b[^>]*>", lambda m: "\n\n" + "#" * int(m.group(1)) + " ", t)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    lines = [re.sub(r"[ \t\r\f\v]+", " ", x).strip() for x in t.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def main():
    src = sys.argv[1].strip()
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 60000
    m = re.fullmatch(r"(?:arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)", src, re.I) or \
        re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5}(?:v\d+)?)", src)
    tries = ([(f"https://arxiv.org/html/{m.group(1)}", "full text (arXiv HTML)"),
              (f"https://ar5iv.labs.arxiv.org/html/{m.group(1)}", "full text (ar5iv)"),
              (f"https://arxiv.org/abs/{m.group(1)}", "ABSTRACT ONLY: no HTML full text; WebFetch the PDF "
               f"https://arxiv.org/pdf/{m.group(1)} with section-specific prompts")]
             if m else [(src, "page text")])
    for url, kind in tries:
        try:
            ctype, raw = get(url)
        except Exception as e:                                   # noqa: BLE001
            print(f"[{url}: {e}]")
            continue
        if "pdf" in ctype.lower() or raw[:4] == b"%PDF":
            print(f"SOURCE {url} is a PDF; no local PDF reader. Use WebFetch on it with section-specific prompts.")
            return
        text = to_text(raw)
        if kind.startswith("full text") and (len(text) < 8000 or "No HTML for" in text[:3000]):
            print(f"[{url}: no usable full text]")
            continue
        print(f"SOURCE {url} | {kind} | total {len(text)} chars | showing {start}-{min(start + n, len(text))}")
        print(text[start:start + n])
        if start + n < len(text):
            print(f"\n[... more: run again with start_char {start + n}]")
        return
    print("NOTHING READABLE FOUND")


if __name__ == "__main__":
    main()
