
"""
    传入父块，通过滑动窗口，将一个父Chunk切分成多个子Chunk
"""
def child_chunks(text: str, size: int = 300, overlap: int = 60) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError('invalid size or overlap')
    chunks = []
    for start in range(0, len(text), size - overlap):
        child = text[start:start + size]
        if child.strip():
            chunks.append(child)
        if start + size >= len(text):
            break
    return chunks
