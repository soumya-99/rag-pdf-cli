import json, os, time
from rich.console import Console

console = Console()

def safe_print(answer, sources):
    console.print('\n[bold]Answer:[/bold]')
    console.print(answer)
    if sources:
        console.print('\n[bold]Sources used:[/bold]')
        for s in sources:
            md = s.metadata if hasattr(s, 'metadata') else s.get('metadata', {})
            console.print(f"- {md.get('source', '<unknown>')} chunk_index={md.get('chunk_index')} char_offset={md.get('char_offset')}")

def save_audit(question, answer, sources):
    out = {
        'ts': time.time(),
        'question': question,
        'answer': answer,
        'sources': [getattr(s, 'metadata', getattr(s,'metadata', {})) for s in sources]
    }
    d = os.path.join('./data','audits')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"audit_{int(time.time())}.json"), 'w') as f:
        json.dump(out, f, indent=2)
