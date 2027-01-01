import os
import json
import time
import base64
import random
import subprocess
import urllib.request

RULES_FILE = "approved_rules.json"
CANON_DIR = "Canonical_Heptapod"
VISION_MODEL = "qwen3.5:9b"
MODELS_DIR_D = r"D:\HeptapodModels"

os.environ["OLLAMA_MODELS"] = MODELS_DIR_D

try:
    urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
except Exception:
    print("Starting Ollama server using D:\\HeptapodModels...")
    subprocess.Popen(["ollama", "serve"], env=os.environ, creationflags=subprocess.CREATE_NO_WINDOW)
    time.sleep(3)

if os.path.exists(RULES_FILE):
    with open(RULES_FILE, "r", encoding="utf-8") as f:
        rules = json.load(f)
else:
    rules = []

imagenes_canonicas = [
    f for f in os.listdir(CANON_DIR) 
    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
]

print(f"Loaded {len(imagenes_canonicas)} 100% NATIVE Heptapod logograms.")
print(f"Approved rules in Codex so far: {len(rules)}\n")

def image_to_base64(ruta):
    with open(ruta, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")

def ask_ollama_vision(prompt_texto, rutas_imagenes):
    url = "http://localhost:11434/api/generate"
    imagenes_b64 = [image_to_base64(r) for r in rutas_imagenes]
    
    datos = {
        "model": VISION_MODEL,
        "prompt": prompt_texto,
        "images": imagenes_b64,
        "format": "json",
        "stream": False
    }
    req = urllib.request.Request(
        url, 
        data=json.dumps(datos).encode("utf-8"), 
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as respuesta:
        resultado = json.loads(respuesta.read().decode("utf-8"))
        return resultado["response"]

HEPTAPOD_BIBLE = """
=== HEPTAPOD B LINGUISTIC & VISUAL BIBLE (ARRIVAL / WOLFRAM RESEARCH) ===
1. HOLISTIC & NON-LINEAR: Heptapod B has no start or end; a single circular logogram expresses an entire thought simultaneously. Heptapods experience past, present, and future at once.
2. EMPTY CENTER LAW: The interior of the circle is ALWAYS open negative space. NEVER draw central dots, spokes, or bicycle wheels. Everything happens ON or RADIATING FROM the circular perimeter ring.
3. THE 12-SECTOR CLOCK GRID: Wolfram Research analyzed these rings by unwrapping them into 12 radial clock segments (1 o'clock to 12 o'clock).
4. THE 4 AUTHENTIC VISUAL CHANNELS SEEN IN THE FILM:
   - Channel A (Ring Thickness / Weight): Heavy ink pools vs. hairline arcs (NOTE: Already claimed by Rule #1 for Verb Tenses—do NOT reuse thickness for other grammar!).
   - Channel B (Outward Tendrils & Splatter): Wispy, tapering ink tendrils and satellite droplets shooting OUTWARD from the perimeter.
   - Channel C (Inward Curves & Loops): Smooth ink bulges, hooks, or secondary arcs curving INWARD toward the empty center.
   - Channel D (Multi-Strand Splitting & Gaps): The main ring splitting into 2–3 parallel hairline strands or breaking cleanly with negative-space gaps.
5. NO COLLISIONS: Every new grammatical rule MUST use a distinct visual mechanism that does not conflict with rules already in the Codex.
"""

rechazadas = []

while True:
    muestra = random.sample(imagenes_canonicas, min(3, len(imagenes_canonicas)))
    rutas_muestra = [os.path.join(CANON_DIR, img) for img in muestra]
    nombres_muestra = [os.path.splitext(img)[0] for img in muestra]

    prompt = f"""
    You are a master xenolinguist reverse-engineering Heptapod B.
    {HEPTAPOD_BIBLE}

    Inspect the 3 attached 100% NATIVE Heptapod logograms ({nombres_muestra}).

    Target Grammar Checklist (pick ONE specific, narrow feature):
    1. Exact Clock Positions for Past vs. Future (refining Rule #1: e.g., Left arc = Past, Right arc = Future)
    2. Negation ("not", "no") using Channel C (Inward hooks/loops) or Channel D (Clean gaps)
    3. Questions ("?") using a distinct outward fork or split at a specific clock hour
    4. Plurals ("many") using parallel strand splitting (Channel D)
    5. Logical Connectors ("And", "Or", "Because") or Conditionals ("If/Then")

    Rules already approved by the user (DO NOT collide with these):
    {json.dumps(rules, ensure_ascii=False)}

    Concepts REJECTED by the user (NEVER propose these again):
    {json.dumps(rechazadas, ensure_ascii=False)}

    STRICT RULE: One visual feature = ONE single grammatical meaning. Never combine unrelated things like "questions OR negation" into one rule.

    Respond ONLY in valid JSON with this exact structure:
    {{
        "id": {len(rules) + 1},
        "source_images_analyzed": {json.dumps(nombres_muestra)},
        "visual_pattern_observed": "Exact stroke/tendril/gap pattern seen in the attached photos",
        "category": "Single specific category (e.g., Negation, Questions, Plurality, Past/Future)",
        "concept": "Short unique name of the single grammatical feature",
        "human_description": "Clear explanation of how this ONE rule works",
        "drawing_instruction": "Exact mathematical/geometric instruction on the 12-segment ring"
    }}
    """

    print(f"Inspecting native Heptapod photos: {nombres_muestra}...")
    
    try:
        respuesta_json = ask_ollama_vision(prompt, rutas_muestra)
        propuesta = json.loads(respuesta_json)

        print("\n" + "="*60)
        print(f"PROPOSAL #{propuesta['id']} [{propuesta['category']}] -> {propuesta['concept']}")
        print(f"Based on Photos: {propuesta['source_images_analyzed']}")
        print(f"Visual Evidence: {propuesta['visual_pattern_observed']}")
        print(f"Grammar Rule:    {propuesta['human_description']}")
        print(f"Drawing Math:    {propuesta['drawing_instruction']}")
        print("="*60)

        decision = input("Approve this rule? (y = yes / n = no / quit = save & exit): ").strip().lower()

        if decision == "y":
            rules.append(propuesta)
            with open(RULES_FILE, "w", encoding="utf-8") as f:
                json.dump(rules, f, indent=4, ensure_ascii=False)
            print("-> Rule committed to Codex!\n")
        elif decision == "quit":
            print("Saving Codex and exiting...")
            break
        else:
            rechazadas.append(f"{propuesta['concept']}: {propuesta['human_description']}")
            print("-> Rule discarded and added to blocklist. Inspecting next batch...\n")

    except Exception as e:
        print(f"Error: {e}")
        break