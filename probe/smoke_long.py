import json
import urllib.request

URL = "http://127.0.0.1:31004/generate"
prompt = (
    "You are a helpful assistant. Please read the following text carefully and "
    "then answer the question.\n\n"
    + "The history of computing spans many decades and includes mechanical, "
    "electromechanical and electronic machines. Early designs used punched cards "
    "and relays, while later systems moved to vacuum tubes, then transistors, "
    "then integrated circuits. Programming models evolved from machine code to "
    "assembly, then to high level languages such as Fortran, Lisp and C. "
    "Networking followed a similar path, from local links to the modern internet.\n\n"
    "Question: in one sentence, what did early designs use?\nAnswer:"
)
payload = {"text": prompt, "sampling_params": {"temperature": 0.0, "max_new_tokens": 48}}
req = urllib.request.Request(
    URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(req, timeout=300) as r:
    out = json.load(r)
print("PROMPT_TOKENS:", out.get("meta_info", {}).get("prompt_tokens"))
print("TEXT:", out.get("text", "")[:300])
