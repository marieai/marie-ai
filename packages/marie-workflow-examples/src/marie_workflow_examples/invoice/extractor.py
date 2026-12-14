"""Extract page-labelled invoice text inside a CPU- and memory-limited guest subprocess."""

from __future__ import annotations

import resource
import sys
from io import BytesIO
from pathlib import Path


def invoice_text(source: Path | bytes) -> str:
    from pypdf import PdfReader

    size = len(source) if isinstance(source, bytes) else source.stat().st_size
    if not 0 < size <= 8 * 1024 * 1024:
        raise ValueError('unsupported invoice size')
    reader = PdfReader(
        BytesIO(source) if isinstance(source, bytes) else source, strict=True
    )
    if reader.is_encrypted or not 0 < len(reader.pages) <= 16:
        raise ValueError('unsupported invoice')
    pages = []
    size = 0
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or '').strip()
        size += len(text.encode())
        if not text or size > 65536:
            raise ValueError('unsupported invoice text')
        pages.append(f'[Page {index}]\n{text}')
    return '\n'.join(pages)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2, 256 * 1024**2))
    try:
        source = (
            sys.stdin.buffer.read(8 * 1024**2 + 1)
            if sys.argv[1] == '-'
            else Path(sys.argv[1])
        )
        output = invoice_text(source)
    except Exception:
        sys.exit(1)
    sys.stdout.write(output)
