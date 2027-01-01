import os
import json
import time
import base64
import random
import subprocess
import urllib.request
from ddgs import DDGS

ARCHIVO_CODEX_360 = "codex_360.json"
CARPETA_CANONICA = "Canonical_Heptapod"
MODELO_VISION = "qwen3.5:9b"
MODELO_CEREBRO = "qwen2.5:14b"
CARPETA_MODELOS_D = r"D:\HeptapodModels"
META_REGLAS = 25

os.environ["OLLAMA_MODELS"] = CARPETA_MODELOS_D

try:
    urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
except Exception:
    print("Starting Ollama server using D:\\HeptapodModels...")
    subprocess.Popen(["ollama", "serve"], env=os.environ, creationflags=subprocess.CREATE_NO_WINDOW)
    time.sleep(3)

if os.path.exists(ARCHIVO_CODEX_360):
    with open(ARCHIVO_CODEX_360, "r", encoding="utf-8") as f:
        reglas = json.load(f)
else:
    reglas = []

imagenes_canonicas = [
    f for f in os.listdir(CARPETA_CANONICA)
    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
]

CURRICULO_360 = [
    ("Verb Tenses (Past, Present, Future)", "Base_Ring (0.96R - 1.04R)"),
    ("Negation (Not, No, Absence)", "Inner_Zone (0.72R - 0.96R)"),
    ("Plurality & Collective Nouns (Many, Group)", "Base_Ring (0.96R - 1.04R)"),
    ("Yes/No Questions & Interrogative Framing", "Outer_Zone (1.04R - 1.40R)"),
    ("Wh- Questions (Who, What, Where, When, Why)", "Outer_Zone (1.04R - 1.40R)"),
    ("Conditional Clauses (If X, then Y)", "Base_Ring (0.96R - 1.04R)"),
    ("Logical Conjunctions (And, Both, Together)", "Base_Ring (0.96R - 1.04R)"),
    ("Logical Disjunctions (Or, Alternative Choice)", "Outer_Zone (1.04R - 1.40R)"),
    ("Causality & Purpose (Because, Therefore, In order to)", "Outer_Zone (1.04R - 1.40R)"),
    ("Possession & Belonging (My, Your, Has, Belongs to)", "Inner_Zone (0.72R - 0.96R)"),
    ("Adjectives & Physical Qualities (Size, Intensity)", "Outer_Zone (1.04R - 1.40R)"),
    ("Adverbs of Manner & Speed (Quickly, Slowly)", "Outer_Zone (1.04R - 1.40R)"),
    ("Spatial Prepositions (Inside, Outside, Above, Below)", "Inner_Zone (0.72R - 0.96R)"),
    ("Directional Motion (Toward, Away from, Through)", "Outer_Zone (1.04R - 1.40R)"),
    ("Numbers & Exact Quantities (Zero, One, Specific Counts)", "Outer_Zone (1.04R - 1.40R)"),
    ("Degree & Comparison (More than, Less than, Equal to)", "Base_Ring (0.96R - 1.04R)"),
    ("Modal Verbs of Necessity (Must, Have to, Need)", "Inner_Zone (0.72R - 0.96R)"),
    ("Modal Verbs of Possibility (Can, Might, Could)", "Inner_Zone (0.72R - 0.96R)"),
    ("Imperatives & Commands (Do this, Offer, Give)", "Outer_Zone (1.04R - 1.40R)"),
    ("Quotation & Reported Speech (Saying, Thinking)", "Base_Ring (0.96R - 1.04R)"),
    ("Reflexive & Mutual Actions (Self, Each other)", "Inner_Zone (0.72R - 0.96R)"),
    ("Existential Statements (There is, Exists)", "Inner_Zone (0.72R - 0.96R)"),
    ("State Change & Process (Becoming, Transforming)", "Base_Ring (0.96R - 1.04R)"),
    ("Uncertainty & Probability (Maybe, Unknown)", "Outer_Zone (1.04R - 1.40R)"),
    ("Focus & Semantic Emphasis Marker", "Base_Ring (0.96R - 1.04R)")
]

def imagen_a_base64(ruta):
    with open(ruta, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")

def llamar_ollama(modelo, prompt_texto, rutas_imagenes=None):
    url = "http://localhost:11434/api/generate"
    datos = {
        "model": modelo,
        "prompt": prompt_texto,
        "format": "json",
        "stream": False
    }
    if rutas_imagenes:
        datos["images"] = [imagen_a_base64(r) for r in rutas_imagenes]

    req = urllib.request.Request(
        url,
        data=json.dumps(datos).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as respuesta:
        resultado = json.loads(respuesta.read().decode("utf-8"))
        return json.loads(resultado["response"])

print(f"Resuming 360-degree Polar Codex ({len(reglas)}/{META_REGLAS} rules already saved)...\n")

indice_tema = len(reglas)
intentos_tema_actual = 0

while len(reglas) < META_REGLAS:
    tema_actual, zona_radial = CURRICULO_360[indice_tema % len(CURRICULO_360)]
    muestra = random.sample(imagenes_canonicas, min(3, len(imagenes_canonicas)))
    rutas_muestra = [os.path.join(CARPETA_CANONICA, img) for img in muestra]
    nombres_muestra = [os.path.splitext(img)[0] for img in muestra]

    print(f"[{len(reglas)+1}/{META_REGLAS}] Designing 360° rule: {tema_actual} in {zona_radial}...")

    try:
        # STEP 1: Vision model ONLY describes raw visual ink shapes it sees (no math!)
        prompt_ojos = f"""
        Look closely at these 3 native Heptapod B logograms from Arrival ({nombres_muestra}).
        Describe 3 distinct, authentic ink stroke details visible on the circular ring (for example: tapering tendrils, double parallel hairline splits, inward crescent hooks, thick ink pools, or small satellite droplets).
        Ignore the empty white center.
        Respond ONLY in JSON: {{"visual_observations": ["detail 1", "detail 2", "detail 3"]}}
        """
        observaciones = llamar_ollama(MODELO_VISION, prompt_ojos, rutas_muestra)

        # STEP 2: Smarter 14B model writes the exact relative polar math & checks for collisions
        reglas_misma_zona = [r for r in reglas if r.get("radial_zone") == zona_radial]

        prompt_cerebro = f"""
        You are the Lead Computational Linguist building a 360-degree polar grammar for Heptapod B.

        VISUAL OBSERVATIONS FROM CANONICAL MOVIE PHOTOS ({nombres_muestra}):
        {json.dumps(observaciones, ensure_ascii=False)}

        GRAMMAR TOPIC TO SOLVE: "{tema_actual}"
        ASSIGNED RADIAL ZONE: "{zona_radial}"
        - Inner_Zone = r between 0.72R and 0.96R
        - Base_Ring = r between 0.96R and 1.04R
        - Outer_Zone = r between 1.04R and 1.40R

        EXISTING RULES ALREADY IN THIS RADIAL ZONE (DO NOT duplicate their shapes):
        {json.dumps(reglas_misma_zona, ensure_ascii=False)}

        STRICT MATH RULES:
        1. NEVER write fixed numbers like "0 degrees", "90 degrees", "270 degrees", or "4 o'clock".
        2. Express ALL angles strictly as algebraic formulas using variables: `theta_start`, `theta_mid`, `theta_end`, and `delta_theta` (e.g., "from theta_start + 0.2*delta_theta to theta_end - 0.2*delta_theta").
        3. Choose a completely unique visual geometry not used by any existing rule in `{zona_radial}`.

        Respond ONLY in valid JSON:
        {{
            "id": {len(reglas) + 1},
            "source_images_analyzed": {json.dumps(nombres_muestra)},
            "visual_pattern_observed": "Specific pattern from the visual observations above",
            "category": "{tema_actual.split('(')[0].strip()}",
            "concept": "Unique 2-4 word name for this rule",
            "radial_zone": "{zona_radial}",
            "visual_mechanism": "Short 5-word summary of the exact shape",
            "human_description": "Clear explanation of how this rule modifies any concept arc",
            "polar_math_instruction": "Pure algebraic polar formula using r, theta_start, theta_mid, theta_end, and delta_theta (NO hardcoded degree numbers)"
        }}
        """

        propuesta = llamar_ollama(MODELO_CEREBRO, prompt_cerebro)

        # Quick programmatic sanity check: ensure no hardcoded "o'clock" or "270 degrees" slipped in
        math_str = propuesta.get("polar_math_instruction", "").lower()
        mecanismos_existentes = [r.get("visual_mechanism", "").lower() for r in reglas_misma_zona]

        if "o'clock" in math_str or "theta" not in math_str:
            intentos_tema_actual += 1
            print(f"   [RETRYING] ({intentos_tema_actual}/5) -> Missing relative theta variables.\n")
        elif propuesta.get("visual_mechanism", "").lower() in mecanismos_existentes:
            intentos_tema_actual += 1
            print(f"   [RETRYING] ({intentos_tema_actual}/5) -> Duplicate mechanism in {zona_radial}.\n")
        else:
            reglas.append(propuesta)
            with open(ARCHIVO_CODEX_360, "w", encoding="utf-8") as f:
                json.dump(reglas, f, indent=4, ensure_ascii=False)
            print(f"   [APPROVED] -> {propuesta['concept']} [{propuesta['visual_mechanism']}]\n")
            indice_tema += 1
            intentos_tema_actual = 0

        if intentos_tema_actual >= 5:
            print("   [SKIPPING] Moving to next topic...\n")
            indice_tema += 1
            intentos_tema_actual = 0

    except Exception as e:
        print(f"   [WARNING] Temporary error, retrying: {e}\n")
        time.sleep(2)

print("="*60)
print(f"DONE! {len(reglas)} continuous 360-degree polar rules saved to '{ARCHIVO_CODEX_360}'.")
print("="*60)
