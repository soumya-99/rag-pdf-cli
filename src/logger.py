import logging
from rich.logging import RichHandler

def get_logger(name: str):
    logging.basicConfig(level='INFO', format='%(message)s', handlers=[RichHandler()])
    return logging.getLogger(name)
