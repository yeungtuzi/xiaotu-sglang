import json, urllib.request
URL = "http://127.0.0.1:31010/generate"
text = ("Geography facts: The capital of France is Paris, a city of 2.1 million people. "
        "The Eiffel Tower is 324 meters tall. The Louvre is the largest museum. "
        "Geography facts: The capital of France is")
body = json.dumps({"text": text, "stream": False, "return_logprob": True,
                   "sampling_params": {"max_new_tokens": 1, "temperature": 0.0,
                                       "ignore_eos": True}}).encode()
req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
d = json.loads(urllib.request.urlopen(req, timeout=300).read())
mi = d.get("meta_info", {})
print("prompt_tokens =", mi.get("prompt_tokens"))
print("cached_tokens =", mi.get("cached_tokens"))
print("out ids =", d.get("output_ids"))
lp = mi.get("output_token_logprobs") or mi.get("input_token_logprobs")
print("logprob =", lp)
text_out = d.get("text")
print("text =", repr(text_out))
