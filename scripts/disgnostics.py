import os, sys, traceback
from dotenv import load_dotenv

load_dotenv()  # lê .env automaticamente

# Suprimir aviso de symlinks no Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

def print_header(title):
    print("\n" + "="*10 + f" {title} " + "="*10 + "\n")

print_header("ENV & VERSIONS")
print("Python:", sys.version.replace("\n"," "))
try:
    import transformers, torch
    import huggingface_hub
    import sentencepiece
    print("transformers:", transformers.__version__)
    print("torch:", torch.__version__)
    print("huggingface_hub:", huggingface_hub.__version__)
    print("sentencepiece: ok")
except Exception as e:
    print("Erro ao importar libs:", e)
    traceback.print_exc()
    sys.exit(1)

from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL = os.getenv("MODEL_NAME", "meta-llama/Llama-2-7b-chat-hf")
TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

opts = {}
if TOKEN:
    opts["token"] = TOKEN

print_header(f"Try load tokenizer for {MODEL}")
tokenizer = None
model = None

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **opts, trust_remote_code=True)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token or "</s>"
        tokenizer.add_special_tokens({"pad_token": tokenizer.pad_token})
except Exception as e:
    print("Falha ao carregar tokenizer:", e)

print_header(f"Try load model {MODEL}")
from transformers.utils import logging
logging.set_verbosity_error()

try:
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map=os.getenv("DEVICE","auto"), **opts, trust_remote_code=True)
    print("Modelo carregado com sucesso")
except Exception as e:
    print("Falha ao carregar modelo:", e)
    print("Fallback para gpt2")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2")

print_header("RESULTADO")
if model:
    print("Tudo pronto — modelo carregado. Teste usando model.generate()")
else:
    print("Modelo não carregado. Verifique mensagens acima.")
