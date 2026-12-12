"""
Parse the hand-edited sector_sample text files (posting + pasted LinkedIn profiles).

Each file: a header, the posting (blank lines you added split it into blocks), then one or more
LinkedIn profiles, each starting after a line containing only ---.
Only the experience entry is kept from a profile: job title, company, dates and the description.
Names, pronouns, headlines, locations and profile links are dropped here and never written out.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "processed" / "sector_sample"

# posting blocks that hold the job description (0-based, in the order they appear); others are
# header, pay, benefits or EEO text. Tickers not listed use the whole posting.
USE_BLOCKS = {
    "CVNA": [1, 2],   # "As a Vehicle Transporter ..." and "Responsibilities ..."
    "DGX": [1],       # "Job Responsibilities ..."
    "CVX": [1],       # "Job Expectations ... Essential Functions ..."
    "ETN": [1],       # "What you'll do ..."
}

DATE_RE = re.compile(r"^(?:[A-Z][a-z]{2} )?\d{4}\s*-\s*(?:Present|(?:[A-Z][a-z]{2} )?\d{4})")
EMPLOY_RE = re.compile(r"\s·\s(?:Full-time|Part-time|Seasonal|Contract|Internship|Self-employed|Freelance|Apprenticeship)\b")
NOISE_RE = re.compile(r"linkedin\.com|https?://|^contact info$|^·$|^·\s*(1st|2nd|3rd)$|^(he|she|they)/(him|her|them)$|"
                      r"helped me get this job|^present$| logo$|^show (all|more)|^…\s*(see )?more$", re.I)
LOC_RE = re.compile(r"(United States|Area|Remote|Hybrid|On-site)\s*$")


def join_lines(lines):
    out = ""
    for ln in (l.strip() for l in lines):
        if not ln:
            continue
        out = out + ln if out.endswith("-") or not out else out + " " + ln
    return out


def split_blocks(lines):
    blocks, cur = [], []
    for ln in lines:
        if ln.strip():
            cur.append(ln)
        elif cur:
            blocks.append(join_lines(cur)); cur = []
    if cur:
        blocks.append(join_lines(cur))
    return blocks


def parse_profile(lines):
    lines = [l.strip() for l in lines]
    lines = [l for l in lines if l]
    di = next((i for i, l in enumerate(lines) if DATE_RE.match(l)), None)
    if di is None:
        return None
    if di >= 1 and EMPLOY_RE.search(lines[di - 1]):            # Title / Company · Full-time / dates
        title, company = lines[di - 2], EMPLOY_RE.split(lines[di - 1])[0]
    else:                                                      # Company / Full-time · 4 yrs / Title / dates
        title = lines[di - 1]
        ci = next((i for i in range(di - 2, -1, -1) if re.match(r"^(Full-time|Part-time)", lines[i])), None)
        company = lines[ci - 1] if ci else ""
    dates = lines[di].split("·")[0].strip()
    body = []
    for l in lines[di + 1:]:
        if NOISE_RE.search(l) or (len(l) < 70 and LOC_RE.search(l)):
            continue
        body.append(l)
    return {"title": title, "company": company, "dates": dates, "text": "\n".join(body)}


def load_pairs():
    pairs = []
    for f in sorted(SAMPLE_DIR.glob("*.txt")):
        raw = f.read_text(encoding="utf-8").splitlines()
        head = dict(re.match(r"^([A-Z ]+?):\s*(.*)$", l).groups() for l in raw[:8] if re.match(r"^[A-Z ]+?:", l))
        ticker = re.search(r"\((\w+)\)", head["COMPANY"]).group(1)
        start = next(i for i, l in enumerate(raw) if "JOB POSTING" in l) + 1
        seps = [i for i, l in enumerate(raw) if l.strip() == "---"]
        end = seps[0] if seps else len(raw)
        blocks = split_blocks(raw[start:end])
        use = USE_BLOCKS.get(ticker, list(range(len(blocks))))
        profiles = []
        for a, b in zip(seps, seps[1:] + [len(raw)]):
            p = parse_profile(raw[a + 1:b])
            if p and len(p["text"].split()) >= 5:
                profiles.append(p)
        pairs.append({
            "ticker": ticker, "company": head["COMPANY"].split(" (")[0], "sector": head.get("SECTOR"),
            "job_title": head["JOB"], "posting_id": head["POSTING ID"].split()[0], "file": f.name,
            "blocks": blocks, "use_blocks": use, "posting_text": " ".join(blocks[i] for i in use),
            "full_posting": " ".join(blocks), "profiles": profiles,
        })
    return pairs


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for p in load_pairs():
        print(f"\n=== {p['ticker']} | {p['job_title']} | {len(p['blocks'])} blocks, using {p['use_blocks']} | "
              f"{len(p['profiles'])} profiles")
        for i, b in enumerate(p["blocks"]):
            print(f"  [{i}] {'USE ' if i in p['use_blocks'] else 'skip'} {len(b.split()):>4} words: {b[:110]}")
        for q in p["profiles"]:
            print(f"  PROFILE: title={q['title']!r} company={q['company']!r} dates={q['dates']!r} "
                  f"words={len(q['text'].split())}\n    {q['text'][:300]!r}")
