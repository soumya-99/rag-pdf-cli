from rich.console import Console
from rich.prompt import Prompt
from ..utils import safe_print, save_audit
import time

console = Console()

class TerminalChat:
    def __init__(self, retriever, qa_chain, settings):
        self.retriever = retriever
        self.qa_chain = qa_chain
        self.settings = settings

    def run(self):
        console.print('[bold green]Chat started. Type "exit" or Ctrl-C to quit.[/bold green]')
        history = []
        while True:
            try:
                q = Prompt.ask('Question').strip()
                if q.lower() in ('exit', 'quit'):
                    console.print('Goodbye.')
                    break
                # run QA chain (retriever is bound into chain)
                res = self.qa_chain.run(question=q)
                # some chains return dicts; handle both
                if isinstance(res, dict) and 'result' in res:
                    answer = res['result']
                    srcs = res.get('source_documents', [])
                elif isinstance(res, dict) and 'answer' in res:
                    answer = res['answer']
                    srcs = res.get('source_documents', [])
                else:
                    answer = res
                    srcs = []
                safe_print(answer, srcs)
                save_audit(q, answer, srcs)
            except KeyboardInterrupt:
                console.print('\nExiting...')
                break
            except Exception as e:
                console.print('[red]Error:[/red]', e)
