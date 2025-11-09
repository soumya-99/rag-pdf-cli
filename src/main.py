from argparse import ArgumentParser
from .config import Settings, load_settings
from .logger import get_logger
from .loaders.pdf_loader import PDFLoader
from .embeddings.embeddings_factory import create_embeddings
from .vectorstore.vectorstore_factory import VectorStoreFactory
from .retriever.retriever_factory import RetrieverFactory
from .chains.qa_chain import create_qa_chain
from .chat.terminal_chat import TerminalChat
import sys
import os

logger = get_logger(__name__)

def cli_entry():
    p = ArgumentParser(description='RAG PDF CLI (Ollama)')
    p.add_argument('--ingest', type=str, help='Path to PDF to ingest')
    p.add_argument('--store-name', type=str, required=True, help='Name for vectorstore (folder)')
    p.add_argument('--chat', action='store_true', help='Launch chat against store-name')
    args = p.parse_args()

    settings = load_settings()

    if args.ingest:
        pdf_path = args.ingest
        if not os.path.exists(pdf_path):
            logger.error('PDF not found: %s', pdf_path)
            sys.exit(1)
        logger.info('Ingesting %s into store %s', pdf_path, args.store_name)
        loader = PDFLoader(pdf_path, chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)
        docs = loader.load()
        embeddings = create_embeddings(settings)
        vs_factory = VectorStoreFactory(settings, embeddings)
        vs = vs_factory.create_from_documents(docs, store_name=args.store_name)
        vs_factory.save(vs, store_name=args.store_name)
        logger.info('Ingestion complete. Vectorstore saved at %s', vs_factory.store_path(args.store_name))
        return

    if args.chat:
        embeddings = create_embeddings(settings)
        vs_factory = VectorStoreFactory(settings, embeddings)
        if not vs_factory.exists(args.store_name):
            logger.error('Store %s not found. Ingest a PDF first.', args.store_name)
            sys.exit(1)
        vs = vs_factory.load(store_name=args.store_name)
        retriever = RetrieverFactory(vs, k=settings.RETRIEVER_K).create()
        qa_chain = create_qa_chain(settings, retriever=retriever)
        chat = TerminalChat(retriever, qa_chain, settings)
        chat.run()
        return

    p.print_help()
