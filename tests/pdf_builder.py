"""Builds a tiny, valid, text-extractable PDF.

Committing a binary fixture would make the test data opaque, and pypdf cannot
write text, so the bytes are assembled here instead. One page per string.
"""


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def build_pdf(pages: list[str]) -> bytes:
    objects: list[bytes] = []

    font_object_number = 3 + 2 * len(pages)
    page_object_numbers = [3 + 2 * i for i in range(len(pages))]

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{n} 0 R" for n in page_object_numbers)
    objects.append(
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("latin-1")
    )

    for index, text in enumerate(pages):
        content_number = page_object_numbers[index] + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Contents {content_number} 0 R "
                f"/Resources << /Font << /F1 {font_object_number} 0 R >> >> >>"
            ).encode("latin-1")
        )

        lines = [line for line in text.splitlines() if line.strip()] or [" "]
        drawn = ["BT", "/F1 11 Tf", "14 TL", "56 730 Td"]
        for line_index, line in enumerate(lines):
            drawn.append(f"({_escape(line)}) Tj")
            if line_index < len(lines) - 1:
                drawn.append("T*")
        drawn.append("ET")
        stream = "\n".join(drawn).encode("latin-1")
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )

    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("latin-1") + body + b"\nendobj\n"

    xref_offset = len(out)
    count = len(objects) + 1
    out += f"xref\n0 {count}\n".encode("latin-1")
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode("latin-1")
    out += f"trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode(
        "latin-1"
    )
    return bytes(out)
