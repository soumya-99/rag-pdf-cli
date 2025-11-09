import requests, json
from ..config import Settings
from typing import Any

class LMStudioAdapter:
    def __init__(self, settings: Settings):
        self.url = settings.LMSTUDIO_API_URL
        if not self.url:
            raise ValueError('LMSTUDIO_API_URL must be set in .env to point to your LMStudio endpoint')
        self.api_key = settings.LMSTUDIO_API_KEY

    def __call__(self, prompt: str) -> str:
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        payload = {
            'messages': [{'role': 'user', 'content': prompt}]
        }
        r = requests.post(self.url, headers=headers, data=json.dumps(payload), timeout=60)
        r.raise_for_status()
        j = r.json()

        # try common shapes: choices[0].message.content, output[0].content, text, result
        if isinstance(j, dict):
            if 'choices' in j and isinstance(j['choices'], list) and j['choices']:
                c0 = j['choices'][0]
                if isinstance(c0, dict) and 'message' in c0 and isinstance(c0['message'], dict):
                    return c0['message'].get('content', '') or str(c0)
                if 'text' in c0:
                    return c0.get('text', '')
            if 'output' in j and isinstance(j['output'], list) and j['output']:
                o0 = j['output'][0]
                if isinstance(o0, dict) and 'content' in o0:
                    # sometimes LMStudio returns [{'content':'...'}]
                    return o0['content']
            for k in ('text','result','message'):
                if k in j:
                    v = j[k]
                    if isinstance(v, dict) and 'content' in v:
                        return v['content']
                    if isinstance(v, str):
                        return v
        # fallback
        return str(j)

def create_chat_llm(settings: Settings) -> LMStudioAdapter:
    return LMStudioAdapter(settings)
