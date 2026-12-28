"""Structure-aware PDF loader. No generated or hand-entered policy answers."""
from dataclasses import dataclass, asdict
from pathlib import Path
import re
import unicodedata
from pypdf import PdfReader

@dataclass(frozen=True)
class Chunk:
    id: str
    file: str
    title: str
    section: str
    page_start: int
    page_end: int
    kind: str
    text: str
    question: str = ""
    answer: str = ""

def clean(text):
    # The supplied PDFs encode currency as a black square before numbers.
    text = re.sub(r"■(?=\d)", "₹", text)
    text = unicodedata.normalize("NFKC", text).replace("\x7f", "•").replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip()

def load_documents(data_dir: Path):
    chunks, inventory = [], []
    for path in sorted(data_dir.glob("*.pdf")):
        reader = PdfReader(path)
        pages = [p.extract_text(extraction_mode="layout") or "" for p in reader.pages]
        title = clean(pages[0].split("Document Code:")[0])
        inventory.append({"file": path.name, "title": title, "pages": len(pages)})
        lines = [(n, line.strip()) for n, page in enumerate(pages, 1) for line in page.splitlines() if line.strip()]
        # Start at the real section, not the inaccurate table-of-contents labels.
        start = next((i for i, (_, s) in enumerate(lines) if re.match(r"^Section 1:", s)), None)
        if start is None:
            raise ValueError(f"No section found in {path.name}")
        lines = lines[start:]
        sections = re.compile(r"^(?:Section\s+(?:\d+(?:\.\d+)?|[A-Z]+-EXT-\d+):|\d+\.\d+\s+)")
        faq = re.compile(r"^Q(\d{3}):\s*(.*)")
        seen_faq = set()
        buf, section, seq = [], "", 0
        def add(kind, heading, rows, question="", answer=""):
            nonlocal seq
            if not rows: return
            seq += 1
            # Preserve table cell boundaries as pipes so rates stay attached to rows.
            value = " ".join(clean(re.sub(r" {2,}", " | ", s)) for _, s in rows)
            chunks.append(Chunk(
                f"{path.stem}-{seq:03}", path.name, title, heading,
                rows[0][0], rows[-1][0], kind, value, question, answer
            ))
        def flush_policy():
            nonlocal buf
            # Keep section boundaries and use a line-based 45-word overlap for long sections.
            part, count = [], 0
            for row in buf:
                words = len(row[1].split())
                if part and count + words > 260:
                    add("policy", section, part)
                    tail, tail_words = [], 0
                    for r in reversed(part):
                        w = len(r[1].split())
                        if tail_words + w > 45: break
                        tail.insert(0, r); tail_words += w
                    part, count = tail, tail_words
                part.append(row); count += words
            if part: add("policy", section, part)
            buf = []
        i = 0
        while i < len(lines):
            page, line = lines[i]
            match = faq.match(line)
            if match:
                flush_policy()
                # Read across page boundaries until first supporting reference.
                rows = [(page, line)]
                j = i+1
                while j < len(lines) and not faq.match(lines[j][1]) and not sections.match(lines[j][1]):
                    rows.append(lines[j]); j += 1
                    if "]" in rows[-1][1] and "Reference" in " ".join(s for _,s in rows):
                        # First closing bracket after the reference.
                        if re.search(r"\[Reference[^\]]+\]", " ".join(s for _,s in rows)): break
                raw = clean(" ".join(s for _,s in rows))
                qa = re.search(r"^Q\d{3}:\s*(.*?)\s*\([^)]*(?:case|query|inquiry)\s+\d+\)\s*(.*?)\s*(\[Reference[^\]]+\])", raw, re.I)
                if qa:
                    question, answer, reference = qa.groups()
                    key = (question.lower(), answer.lower())
                    if key not in seen_faq:
                        seen_faq.add(key)
                        add("faq", f"FAQ Q{match.group(1)} • {reference.strip('[]')}", rows, question, answer)
                else:
                    # Unrecognized format: preserve the block as evidence instead of dropping it.
                    add("policy", f"FAQ Q{match.group(1)}", rows)
                # Skip repetitive administrative metadata before next FAQ/heading.
                i = j
                while i < len(lines) and not faq.match(lines[i][1]) and not sections.match(lines[i][1]):
                    i += 1
                continue
            if sections.match(line):
                flush_policy()
                section = clean(line)
                # A section heading is carried in metadata, not duplicated in text.
            else:
                buf.append((page, line))
            i += 1
        flush_policy()
    if not chunks: raise ValueError("No chunks found. Place assessment PDFs in data/.")
    return chunks, inventory

if __name__ == "__main__":
    import json
    chunks, inventory = load_documents(Path(__file__).parent / "data")
    print(json.dumps({"documents":inventory,"chunks":len(chunks),"faq":sum(c.kind=="faq" for c in chunks)}, ensure_ascii=False, indent=2))
