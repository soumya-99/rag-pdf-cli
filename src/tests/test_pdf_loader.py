from src.loaders.pdf_loader import PDFLoader
def test_chunking():
    loader = PDFLoader.__new__(PDFLoader)
    loader.chunk_size = 50
    loader.chunk_overlap = 10
    text = 'x'*120
    chunks = loader._chunk_text(text)
    assert len(chunks) >= 2
