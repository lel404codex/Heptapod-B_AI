import os
import json
import math
import time
import hashlib
import subprocess
import urllib.request
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

import word_glyphs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CODEX_360_FILE = os.path.join(BASE_DIR, "codex_360.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "Generated_Logograms")
CANONICALS_FILE = os.path.join(BASE_DIR, "canonicals_360.json")
BRAIN_MODEL = "qwen2.5:14b"
MODELS_DIR_D = r"D:\HeptapodModels"

# Radio de referencia (R=300 en canvas 1024): thicknesses de spec a esta escala.
R_REF = 300.0

os.makedirs(OUTPUT_DIR, exist_ok=True)

try:
    with open(CODEX_360_FILE, "r", encoding="utf-8") as f:
        CODEX = json.load(f)
except OSError:
    CODEX = []

CODEX_RESUMEN = [
    {
        "id": r.get("id"),
        "category": r.get("category"),
        "concept": r.get("concept"),
        "zone": r.get("radial_zone"),
    }
    for r in CODEX
    if isinstance(r, dict)
]


def _ensure_ollama_server():
    """Arranca Ollama solo cuando se va a compilar con IA (no al importar)."""
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
        return
    except Exception:
        print("Starting Ollama server using D:\\HeptapodModels...")
        env = dict(os.environ)
        env["OLLAMA_MODELS"] = MODELS_DIR_D
        subprocess.Popen(
            ["ollama", "serve"],
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        time.sleep(3)


def compile_phrase_with_ai(human_phrase):
    _ensure_ollama_server()
    prompt = f"""
    You are the Semantic Compiler for Heptapod B.
    Translate the following human phrase into a non-linear semantic blueprint using ONLY the 25 official rules in the Codex below.

    HUMAN PHRASE: "{human_phrase}"

    OFFICIAL 25-RULE CODEX:
    {json.dumps(CODEX_RESUMEN, ensure_ascii=False)}

    Task:
    1. Break the sentence down into 2 to 6 core semantic concepts (nouns, verbs, or root ideas).
    2. Assign each concept a `weight` (1 to 3) based on its importance in the sentence.
    3. Attach the exact `rule_ids` (from 1 to 25) that grammatically modify that specific concept (for example: Rule 1 for past/future tense, Rule 2 for negation 'not/no', Rule 3 for plural 'many', Rule 4 for yes/no question, Rule 5 for wh-question, Rule 6 for 'if/then', Rule 7 for 'and', Rule 8 for 'or', Rule 9 for 'because', Rule 10 for possession, Rule 11 for adjectives, Rule 12 for adverbs, etc.). Be exhaustive: adjectives describing a noun MUST get Rule 11, adverbs of manner/speed Rule 12, negation Rule 2, plural nouns Rule 3, yes/no questions Rule 4, wh-questions Rule 5, conditions Rule 6, conjunctions Rule 7, alternatives Rule 8, causes Rule 9, possession Rule 10, numbers Rule 15, commands Rule 19.

    4. For noun concepts, add "role": "subject" if the noun is the subject of the verb, "object" if it is the object, otherwise "" (empty string). Verbs and adjectives get "".
    Respond ONLY in valid JSON:
    {{
        "concepts": [
            {{
                "root_word": "base English lemma (e.g., 'human', 'time', 'weapon', 'learn')",
                "weight": 2,
                "rule_ids": [1, 2],
                "role": "subject"
            }}
        ]
    }}
    """
    url = "http://localhost:11434/api/generate"
    # Temperatura 0: la traduccion (blueprint) es estable para la misma
    # phrase; la variacion entre renders la aporta el renderizador, no el LLM.
    payload = {
        "model": BRAIN_MODEL,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    text = str(result.get("response", "")).strip()
    if text.startswith("```"):
        text = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith("```")
        ).strip()
    return json.loads(text)


def _seed32(valor):
    return int(valor) % (2 ** 32)


def polar_to_xy(cx, cy, r, theta_rad):
    return (cx + r * math.cos(theta_rad), cy + r * math.sin(theta_rad))


def _ink_stamp(draw, x, y, radio, fill=0):
    """Estampa un circulo de ink irregularizable por quien llama."""
    radio = max(0.6, float(radio))
    draw.ellipse([x - radio, y - radio, x + radio, y + radio], fill=fill)


def _smooth_noise(rng, steps, amplitud, sigma=3):
    if steps < 3 or amplitud <= 0:
        return np.zeros(steps)
    noise = gaussian_filter(rng.normal(0, 1, steps), sigma=sigma, mode="nearest")
    std_dev = float(np.std(noise))
    if std_dev > 0:
        noise = noise * (amplitud / std_dev)
    return noise


def _periodic_noise(rng, n, amplitud, sigma=6):
    """Ruido soft periodico en el indice (sin costura al cerrar el circulo)."""
    if n < 8 or amplitud <= 0:
        return np.zeros(n)
    triple = gaussian_filter(rng.normal(0, 1, n * 3), sigma=sigma, mode="nearest")
    noise = triple[n:2 * n]
    std_dev = float(np.std(noise))
    if std_dev > 0:
        noise = noise * (amplitud / std_dev)
    return noise


def draw_brush_stroke(draw, puntos, thicknesses, fill=0, seed=None, jitter=0.22):
    """Trazo continuo por sellos solapados, con jitter organico de edge.

    - Densifica la ruta a <=1.5px (sin esto, rutas con pocos puntos quedan
      punteadas como cuentas).
    - Si hay seed: jitter correlacionado de radio y desplazamiento
      perpendicular al eje, para que ningun edge sea una curva perfecta.
    """
    if not puntos:
        return
    thicknesses = np.asarray(thicknesses, dtype=float)
    if thicknesses.shape[0] != len(puntos):
        thicknesses = np.full(len(puntos), float(thicknesses.flat[0]) if thicknesses.size else 4.0)

    mean_thickness = float(np.mean(thicknesses)) if thicknesses.size else 4.0
    # El step denso lo manda el tramo mas fino (puntas ahusadas): si no,
    # los extremos quedan como cuentas punteadas separadas.
    thin_thickness = float(np.percentile(thicknesses, 5)) if thicknesses.size else mean_thickness
    dense_step = min(10.0, max(1.2, thin_thickness * 0.5))
    dense_points = []
    dense_thicknesses = []
    for i in range(len(puntos) - 1):
        x0, y0 = puntos[i]
        x1, y1 = puntos[i + 1]
        dist = math.hypot(x1 - x0, y1 - y0)
        seg_steps = max(1, int(math.ceil(dist / dense_step)))
        for j in range(seg_steps):
            t = j / seg_steps
            dense_points.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
            dense_thicknesses.append(thicknesses[i] + (thicknesses[i + 1] - thicknesses[i]) * t)
    dense_points.append(puntos[-1])
    dense_thicknesses.append(thicknesses[-1])
    puntos = dense_points
    thicknesses = np.asarray(dense_thicknesses, dtype=float)
    n = len(puntos)

    if seed is not None and fill == 0 and n >= 8:
        rng = np.random.default_rng(_seed32(seed))
        # Correlacion de ~0.6x el thickness medio (px del canvas actual): en
        # latigos cortos el jitter no debe variar cada pocos px (oruga).
        sigma_j = max(2.0, (mean_thickness * 1.8) / dense_step)
        mult = 1.0 + _smooth_noise(rng, n, jitter, sigma=sigma_j)
        mult = np.clip(mult, 0.55, 1.6)
        # Desplazamiento proporcional al thickness LOCAL (no al medio): en los
        # tramos finos el eje no serpentea; en los gruesos se ensancha soft.
        lateral_shift = _smooth_noise(rng, n, 1.0, sigma=sigma_j) * thicknesses * 0.03
        pts = np.asarray(puntos, dtype=float)
        tang = np.gradient(pts, axis=0)
        norma = np.hypot(tang[:, 0], tang[:, 1])
        norma[norma == 0] = 1.0
        tang = tang / norma[:, None]
        normal = np.column_stack([-tang[:, 1], tang[:, 0]])
        pts = pts + normal * lateral_shift[:, None]
        puntos = [(float(x), float(y)) for x, y in pts]
        thicknesses = thicknesses * mult

    last = None
    last_i = 0
    last_idx = n - 1
    for i, (x, y) in enumerate(puntos):
        # Separacion adaptada al thickness LOCAL: en puntas finas hay que sellar
        # mucho mas seguido o el stroke se parte en cuentas punteadas.
        spacing = max(0.9, min(float(thicknesses[i]), float(thicknesses[last_i])) * 0.18)
        if (
            last is None
            or i == last_idx
            or math.hypot(x - last[0], y - last[1]) >= spacing
        ):
            _ink_stamp(draw, x, y, thicknesses[i] / 2.0, fill=fill)
            last = (x, y)
            last_i = i


def _bezier_stroke(draw, p0, p1, p2, grosor_inicio, seed):
    """Latigo curvo cuadratico con afinamiento dramatico (puntas/ramas)."""
    steps = 28
    puntos = []
    thicknesses = []
    for i in range(steps):
        t = i / (steps - 1)
        u = 1.0 - t
        x = u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0]
        y = u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]
        puntos.append((x, y))
        thicknesses.append(grosor_inicio * (0.45 + 0.55 * (1.0 - t) ** 0.4))
    draw_brush_stroke(draw, puntos, thicknesses, seed=seed, jitter=0.12)


def _arc_points(cx, cy, r_base, t_start, t_end, seed, wave_amp=0.0, wave_freq=6, ruido_amp=1.8):
    steps = int(max(48, min(1400, abs(t_end - t_start) * max(float(r_base), 1.0) * 2.0)))
    angles = np.linspace(t_start, t_end, steps)
    rng = np.random.default_rng(_seed32(seed))
    radial_noise = _smooth_noise(rng, steps, ruido_amp, sigma=4)
    progress = np.linspace(0.0, 1.0, steps)
    wave = wave_amp * np.sin(progress * wave_freq * math.pi) if wave_amp else 0.0
    radii = r_base + radial_noise + wave
    puntos = [
        (cx + r * math.cos(a), cy + r * math.sin(a))
        for r, a in zip(radii, angles)
    ]
    return puntos, progress, angles


def _width_by_profile(progress, thickness, profile):
    progress = np.asarray(progress, dtype=float)
    envelope = np.sin(np.clip(progress, 0.0, 1.0) * math.pi)
    if profile == "afilado":
        factor = 0.05 + 0.95 * envelope ** 0.55
    elif profile == "constante":
        factor = np.ones_like(progress)
    else:  # "fusion": extremos >=55% para fundirse en el anillo
        factor = 0.55 + 0.45 * envelope ** 0.6
    return float(thickness) * factor


def draw_organic_arc(draw, cx, cy, r_base, t_start, t_end, thickness, seed, wave_amp=0.0, wave_freq=6, profile="fusion"):
    puntos, progress, _ = _arc_points(
        cx, cy, r_base, t_start, t_end, seed,
        wave_amp=wave_amp, wave_freq=wave_freq,
        ruido_amp=min(2.6, max(0.9, thickness * 0.08)),
    )
    draw_brush_stroke(
        draw, puntos, _width_by_profile(progress, thickness, profile),
        seed=_seed32(seed) + 555, jitter=0.18,
    )


def draw_tendril(draw, cx, cy, r_inicio, r_fin, theta_base, curve_rad, grosor_inicio, seed):
    """Latigo largo: sale radial, se curva en hook al final y afina tarde.

    La curvatura es angular total aplicada solo en el last tramo:
    en tentaculos cortos los llamantes deben pasar valores pequenos.
    """
    steps = 64
    rng = np.random.default_rng(_seed32(seed))
    ang_noise = _smooth_noise(rng, steps, 0.0025, sigma=10)

    puntos = []
    thicknesses = []
    for i in range(steps):
        t = i / (steps - 1)
        r = r_inicio + (r_fin - r_inicio) * t
        # Curva gradual en todo el recorrido (dedo/tentaculo soft, no garra):
        # concentrar el giro al final producia ganchos en forma de cuerno.
        hook = t ** 1.5
        a = theta_base + curve_rad * hook + ang_noise[i]
        puntos.append(polar_to_xy(cx, cy, r, a))
        # Grueso hasta el final y punta roma: los dedos canonicos no afinan
        # a aguja, terminan en extremo redondeado con ventosa.
        thicknesses.append(grosor_inicio * (0.30 + 0.70 * (1.0 - t) ** 0.55))
    draw_brush_stroke(draw, puntos, thicknesses, seed=_seed32(seed) + 31, jitter=0.12)
    _ink_stamp(draw, puntos[-1][0], puntos[-1][1], max(1.2, grosor_inicio * 0.22))


def draw_inner_crescent(draw, cx, cy, r_ancla, r_profundidad, t_start, t_end, thickness):
    # Sirve tambien para crecientes hacia fuera (r_profundidad > r_ancla).
    steps = 52
    angles = np.linspace(t_start, t_end, steps)
    progress = np.linspace(0.0, 1.0, steps)
    dip = np.sin(progress * math.pi)
    radii = r_ancla - (r_ancla - r_profundidad) * dip
    puntos = [
        (cx + r * math.cos(a), cy + r * math.sin(a))
        for r, a in zip(radii, angles)
    ]
    thicknesses = float(thickness) * (0.30 + 0.70 * dip ** 0.6)
    seed = int(r_ancla * 13 + t_start * 9973 + t_end * 733)
    draw_brush_stroke(draw, puntos, thicknesses, seed=seed, jitter=0.16)


def draw_droplet(draw, cx, cy, r, theta, droplet_radius, seed=None):
    """Salpicadura irregular: nucleo amorfo + gotitas satelite cercanas."""
    if seed is None:
        seed = int(r * 7 + theta * 997)
    rng = np.random.default_rng(_seed32(seed))
    x0, y0 = polar_to_xy(cx, cy, r, theta)
    tangent = (-math.sin(theta), math.cos(theta))
    radial = (math.cos(theta), math.sin(theta))
    _ink_stamp(draw, x0, y0, droplet_radius * rng.uniform(0.8, 1.0))
    for _ in range(8):
        off_t = rng.normal(0, 0.42 * droplet_radius)
        off_r = rng.normal(0, 0.38 * droplet_radius)
        x = x0 + tangent[0] * off_t + radial[0] * off_r
        y = y0 + tangent[1] * off_t + radial[1] * off_r
        _ink_stamp(draw, x, y, droplet_radius * rng.uniform(0.35, 0.75))
    for _ in range(3):
        angle = theta + rng.normal(0, 0.9)
        dist = droplet_radius * rng.uniform(1.5, 2.1)
        _ink_stamp(
            draw,
            x0 + math.cos(angle) * dist,
            y0 + math.sin(angle) * dist,
            droplet_radius * rng.uniform(0.12, 0.22),
        )


def draw_ink_pool(draw, cx, cy, r_ref, theta, pool_radius, seed, spines=(5, 10), spine_length=1.0, orientation="", with_mass=True):
    """Pseudopodios canonico: mancha amorfa alargada + spines + satelites.

    Imita los racimos de ink de las fotos nativas (p. ej. el cluster de
    "Human1" o los pools de "Time1"): mass principal de sellos solapados,
    5-9 spines latigo radiantes (sesgo hacia fuera, ~30% hacia dentro),
    gotas en algunas puntas, bifurcaciones ocasionales y salpicadura.
    """
    rng = np.random.default_rng(_seed32(seed))
    x0, y0 = polar_to_xy(cx, cy, r_ref, theta)
    tangent = (-math.sin(theta), math.cos(theta))
    radial = (math.cos(theta), math.sin(theta))

    # Masa tangencial opcional: el render generico ya no la usa (la mass es
    # una hinchazon del propio stroke, ver swellings en draw_base_ring);
    # se conserva para llamadas directas a esta funcion.
    if with_mass:
        n_mass = 26
        mass_ang = theta + np.linspace(-2.2, 2.2, n_mass) * (pool_radius / max(r_ref, 1.0))
        mass_rad = r_ref + _smooth_noise(rng, n_mass, pool_radius * 0.08, sigma=3)
        mass_pts = [(cx + r * math.cos(a), cy + r * math.sin(a)) for r, a in zip(mass_rad, mass_ang)]
        mass_prog = np.linspace(0.0, 1.0, n_mass)
        draw_brush_stroke(
            draw, mass_pts, pool_radius * 2.6 * (0.55 + 0.45 * np.sin(mass_prog * math.pi)),
            seed=int(rng.integers(0, 2 ** 31)), jitter=0.08,
        )
    # Sin sellos sueltos alrededor: la mass es un solo stroke tangencial
    # ahusado que se funde con el anillo (nada de cuentas/uvas).

    # Puas radiantes: pocas, gruesas en la base, de lengua soft.
    n_spines = int(rng.integers(spines[0], spines[1] + 1))
    for _ in range(n_spines):
        # Orientacion gramatical (Chiang): sujeto = trazos paralelos al verbo
        # (dedos tangenciales al anillo); objeto = perpendiculares (radiales).
        if orientation == "parallel":
            inward = False
            dir_a = theta + (math.pi / 2 if rng.random() < 0.5 else -math.pi / 2) + rng.normal(0, 0.35)
        elif orientation == "perpendicular":
            inward = False
            dir_a = theta + rng.normal(0, 0.4)
        else:
            inward = rng.random() < 0.10
            dir_a = theta + (math.pi if inward else 0.0) + rng.normal(0, 0.5)
        length = pool_radius * rng.uniform(2.6, 5.2) * (0.35 if inward else 1.15) * spine_length * (1.5 if orientation == "parallel" else 1.0)
        ux, uy = math.cos(dir_a), math.sin(dir_a)
        px, py = -uy, ux
        _spine_off = pool_radius * (1.1 if orientation == "parallel" else 0.8)
        sx, sy = x0 + ux * _spine_off, y0 + uy * _spine_off
        ex, ey = sx + ux * length, sy + uy * length
        # Las spines hacia dentro nunca cruzan el vacio central (Empty Center Law).
        r_min = 0.77 * r_ref
        d_end = math.hypot(ex - cx, ey - cy)
        if d_end < r_min:
            r_start = math.hypot(sx - cx, sy - cy)
            if r_start > r_min:
                f = (r_start - r_min) / max(1e-6, r_start - d_end)
                ex, ey = sx + (ex - sx) * f, sy + (ey - sy) * f
        r_max = cx * 0.985
        d_max = math.hypot(ex - cx, ey - cy)
        if d_max > r_max:
            ex = cx + (ex - cx) * (r_max / d_max)
            ey = cy + (ey - cy) * (r_max / d_max)
        drift = rng.normal(0, length * 0.20)
        mx, my = (sx + ex) / 2.0 + px * drift, (sy + ey) / 2.0 + py * drift
        spine_thickness = pool_radius * rng.uniform(0.22, 0.40)
        _bezier_stroke(draw, (sx, sy), (mx, my), (ex, ey), spine_thickness, int(rng.integers(0, 2 ** 31)))
        if rng.random() < 0.55:
            _ink_stamp(draw, ex, ey, spine_thickness * rng.uniform(0.22, 0.32))
        if rng.random() < 0.25:
            dir2 = dir_a + (rng.uniform(0.5, 0.9) * (1 if rng.random() < 0.5 else -1))
            ex2, ey2 = mx + math.cos(dir2) * length * 0.38, my + math.sin(dir2) * length * 0.38
            if math.hypot(ex2 - cx, ey2 - cy) >= 0.77 * r_ref and math.hypot(ex2 - cx, ey2 - cy) <= cx * 0.985:
                _bezier_stroke(
                    draw, (mx, my), ((mx + ex2) / 2, (my + ey2) / 2), (ex2, ey2),
                    spine_thickness * 0.55, int(rng.integers(0, 2 ** 31)),
                )

    # Micro-salpica de textura alrededor del racimo (1-3px @1024: demasiado
    # pequena para leerse como gota-regla; los nativos tienen ~70 de estas).
    for _ in range(int(rng.integers(8, 15))):
        angle = theta + rng.normal(0, 1.1)
        dist = pool_radius * rng.uniform(1.2, 2.4)
        x = x0 + math.cos(angle) * dist
        y = y0 + math.sin(angle) * dist
        d_c = math.hypot(x - cx, y - cy)
        if d_c < 0.76 * r_ref or d_c > cx * 0.985:
            continue
        _ink_stamp(draw, x, y, max(1.1, pool_radius * rng.uniform(0.06, 0.14)))


def apply_polar_rule(draw, cx, cy, R, t_start, t_end, rule_id, seed):
    t_mid = (t_start + t_end) / 2.0
    dt = t_end - t_start
    s = R / R_REF  # thicknesses de spec a R=300

    # BASE RING RULES (0.96R - 1.04R). Ninguna regla sustituye al anillo base.
    if rule_id == 1:  # Verb Tenses: UNA wave sobre el anillo (codex: oscilacion angular)
        draw_organic_arc(
            draw, cx, cy, R, t_mid - 0.28 * dt, t_mid + 0.28 * dt,
            13 * s, seed + 1, wave_amp=0.030 * R, wave_freq=6, profile="fusion",
        )
    elif rule_id == 3:  # Plurality: Triple parallel strand split
        for k, offset in enumerate((-0.045 * R, 0.0, 0.045 * R)):
            draw_organic_arc(
                draw, cx, cy, R + offset, t_start + 0.08 * dt, t_end - 0.08 * dt,
                (15 if k == 1 else 12) * s, seed + 3 + k * 31, profile="fusion",
            )
    elif rule_id == 6:  # Conditional Clauses: Y-branching bifurcation
        draw_tendril(draw, cx, cy, R, 1.30 * R, t_mid - 0.05 * dt, -0.10, 14 * s, seed + 6)
        draw_tendril(draw, cx, cy, R, 1.30 * R, t_mid + 0.05 * dt, 0.10, 14 * s, seed + 60)
    elif rule_id == 7:  # Logical Conjunctions: Double parallel splits
        for k, offset in enumerate((-0.032 * R, 0.032 * R)):
            draw_organic_arc(
                draw, cx, cy, R + offset, t_mid - 0.35 * dt, t_mid + 0.35 * dt,
                12 * s, seed + 7 + k * 17, profile="fusion",
            )
    elif rule_id == 16:  # Degree & Comparison: Tendril with thick pool tip
        draw_tendril(draw, cx, cy, R, 1.24 * R, t_mid, 0.07, 15 * s, seed + 16)
        draw_droplet(draw, cx, cy, 1.25 * R, t_mid + 0.10, 11 * s, seed=seed + 160)
    elif rule_id == 20:  # Quotation & Reported Speech: Looping tendril split
        draw_inner_crescent(draw, cx, cy, 1.03 * R, 1.17 * R, t_mid - 0.35 * dt, t_mid + 0.35 * dt, 14 * s)
    elif rule_id == 23:  # State Change & Process: Tendril into inward crescent
        draw_tendril(draw, cx, cy, R, 1.20 * R, t_start + 0.2 * dt, 0.08, 13 * s, seed + 23)
        draw_inner_crescent(draw, cx, cy, R, 0.86 * R, t_start + 0.55 * dt, t_start + 0.75 * dt, 16 * s)
    elif rule_id == 25:  # Focus & Emphasis: Thick inward crescent hook
        draw_inner_crescent(draw, cx, cy, R, 0.88 * R, t_mid - 0.12 * dt, t_mid + 0.12 * dt, 20 * s)

    # INNER ZONE RULES (>=0.82R): the band 0.72R-0.82R is RESERVED for the word
    # lexicon lane (word_glyphs.LANE_R = 0.775R, marks span ~0.73-0.82R), so every
    # inner feature is lifted to keep its ink above ~0.82R.
    elif rule_id == 2:  # Negation: Single heavy droplet
        draw_droplet(draw, cx, cy, 0.875 * R, t_mid, 13 * s, seed=seed + 2)
    elif rule_id == 10:  # Possession: Two inward crescent hooks
        draw_inner_crescent(draw, cx, cy, R, 0.855 * R, t_start + 0.16 * dt, t_start + 0.34 * dt, 16 * s)
        draw_inner_crescent(draw, cx, cy, R, 0.855 * R, t_end - 0.34 * dt, t_end - 0.16 * dt, 16 * s)
    elif rule_id == 13:  # Spatial Prepositions: Parallel inner arcs
        draw_organic_arc(draw, cx, cy, 0.885 * R, t_mid - 0.3 * dt, t_mid + 0.3 * dt, 13 * s, seed + 13, profile="fusion")
        draw_organic_arc(draw, cx, cy, 0.835 * R, t_mid - 0.22 * dt, t_mid + 0.22 * dt, 9 * s, seed + 131, profile="fusion")
    elif rule_id == 17:  # Modal Necessity: Cluster of heavy inner blobs
        for k, d_ang in enumerate((-0.15 * dt, 0.0, 0.15 * dt)):
            draw_droplet(draw, cx, cy, 0.855 * R, t_mid + d_ang, 9 * s, seed=seed + 17 + k * 7)
    elif rule_id == 18:  # Modal Possibility: Satellite droplets
        for k, d_ang in enumerate((-0.3 * dt, -0.1 * dt, 0.1 * dt, 0.3 * dt)):
            draw_droplet(draw, cx, cy, 0.86 * R, t_mid + d_ang, 6 * s, seed=seed + 18 + k * 7)
    elif rule_id == 21:  # Reflexive Actions: Deep inward crescent
        draw_inner_crescent(draw, cx, cy, R, 0.855 * R, t_mid - 0.12 * dt, t_mid + 0.12 * dt, 17 * s)
    elif rule_id == 22:  # Existential Statements: Inner tendril + droplet
        draw_tendril(draw, cx, cy, 0.96 * R, 0.85 * R, t_mid, -0.06, 14 * s, seed + 22)
        draw_tendril(draw, cx, cy, 0.96 * R, 0.855 * R, t_mid + 0.07 * dt, -0.02, 8 * s, seed + 221)
        draw_droplet(draw, cx, cy, 0.85 * R, t_mid - 0.08, 7 * s, seed=seed + 220)

    # OUTER ZONE RULES (1.04R - 1.40R)
    elif rule_id == 4:  # Yes/No Questions: Forked tendril
        draw_tendril(draw, cx, cy, 1.02 * R, 1.34 * R, t_mid, 0.0, 16 * s, seed + 4)
        draw_tendril(draw, cx, cy, 1.16 * R, 1.36 * R, t_mid, 0.14, 10 * s, seed + 41)
    elif rule_id == 5:  # Wh- Questions: Curved tendril
        draw_tendril(draw, cx, cy, 1.02 * R, 1.38 * R, t_mid, 0.18, 17 * s, seed + 5)
    elif rule_id == 8:  # Logical Disjunctions (Or): Double split tendrils
        draw_tendril(draw, cx, cy, 1.03 * R, 1.34 * R, t_mid - 0.08 * dt, -0.12, 12 * s, seed + 8)
        draw_tendril(draw, cx, cy, 1.03 * R, 1.34 * R, t_mid + 0.08 * dt, -0.12, 12 * s, seed + 81)
    elif rule_id == 9:  # Causality & Purpose: crescent hook saliente en zona exterior
        draw_inner_crescent(draw, cx, cy, 1.03 * R, 1.14 * R, t_mid - 0.28 * dt, t_mid + 0.28 * dt, 14 * s)
    elif rule_id == 11:  # Adjectives: tendrils cortos en ambos extremos del arco
        draw_tendril(draw, cx, cy, 1.03 * R, 1.30 * R, t_start + 0.1 * dt, -0.08, 12 * s, seed + 11)
        draw_tendril(draw, cx, cy, 1.03 * R, 1.30 * R, t_end - 0.1 * dt, 0.08, 12 * s, seed + 111)
    elif rule_id == 12:  # Adverbs: Short tapering tendril
        draw_tendril(draw, cx, cy, 1.03 * R, 1.26 * R, t_mid, 0.07, 11 * s, seed + 12)
    elif rule_id == 14:  # Directional Motion: Long tapering tendril
        draw_tendril(draw, cx, cy, 1.02 * R, 1.40 * R, t_mid, 0.06, 18 * s, seed + 14)
    elif rule_id == 15:  # Numbers: Double tendrils + droplet
        draw_tendril(draw, cx, cy, 1.03 * R, 1.32 * R, t_mid - 0.06 * dt, 0.05, 10 * s, seed + 15)
        draw_tendril(draw, cx, cy, 1.03 * R, 1.32 * R, t_mid + 0.06 * dt, 0.05, 10 * s, seed + 151)
        draw_droplet(draw, cx, cy, 1.36 * R, t_mid, 7 * s, seed=seed + 150)
    elif rule_id == 19:  # Imperatives: Thick pool + hook (pool fundido al anillo)
        draw_droplet(draw, cx, cy, 1.10 * R, t_mid, 14 * s, seed=seed + 19)
        draw_tendril(draw, cx, cy, 1.10 * R, 1.32 * R, t_mid, -0.08, 12 * s, seed + 191)
    elif rule_id == 24:  # Uncertainty: Split tendril + satellite droplet
        draw_tendril(draw, cx, cy, 1.04 * R, 1.30 * R, t_mid, 0.10, 11 * s, seed + 24)
        draw_tendril(draw, cx, cy, 1.04 * R, 1.22 * R, t_mid - 0.06 * dt, 0.02, 8 * s, seed + 241)
        draw_droplet(draw, cx, cy, 1.35 * R, t_mid + 0.1 * dt, 6 * s, seed=seed + 240)


def draw_base_ring(draw, cx, cy, R, segmentos, origin_angle, global_seed, render_seed=None, estilo=None):
    """Arcos segmentados por concept, como en las fotos nativas (no un
    anillo cerrado perfecto: la mayoria de los canonicos son arcos abiertos
    con extremos ahusados y gaps entre segmentos).

    Rasgos medidos en Canonical_Heptapod/ (22 piezas, escala 1024):
    - Huecos: mediana 7% del circulo abierto, gap maximo tipico ~24deg.
    - Ancho por segmento muy variable (mediana 26px, p90 ~85px por racimos).
    - Nearly circular centerline (std_dev ~3% of R), soft brush edges.
    - Una SOLA hebra por arco (como Ian/Weapon): sin lineas paralelas
      decorativas; toda hebra extra codifica una regla del codex.
    - Pools de pincel al iniciar cada concept (grandes en el principal),
      sin gotas/tentaculos aleatorios: el logograma debe poder traducirse.
    """
    escala = R / R_REF
    if render_seed is None:
        render_seed = global_seed
    if estilo is None:
        estilo = {"pressure": 1.0, "pools": 1.0, "gaps": 1.0, "waviness": 1.0}
    # Dos corrientes sembradas: estructura (de la phrase: tipos de frontera)
    # y estilo (de la variacion de este render: waviness, pressure, tamanos,
    # textura). La gramatica (concepts, pesos, rules) no varia nunca.
    rng = np.random.default_rng(_seed32(render_seed))
    rng_estructura = np.random.default_rng(_seed32(global_seed + 999331))

    amps = []
    fases = []
    for k in range(1, 7):
        amps.append(rng.uniform(0.0, 1.0) * (0.0105 * R) * estilo["waviness"] / (k ** 0.7))
        fases.append(rng.uniform(0.0, 2.0 * math.pi))
    phase_mod = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(3)]
    # Presion global por phrase y render: logogramas finos y secos (Louise)
    # o gruesos/empapados (Time), modulada por el tone elegido.
    global_pressure = rng.uniform(0.85, 1.45) * estilo["pressure"]

    # Plan de border_plans entre segmentos de concept, medido en los nativos:
    # gaps de pincel levantado (mediana ~7% del circulo, maximo ~24deg),
    # encuentros con ahusamiento, o solapes que engrosan la union.
    n_seg = len(segmentos)
    border_plans = []
    for _i in range(n_seg):
        u_br = rng_estructura.random()
        if u_br < 0.40:
            mag_br = rng.uniform(0.06, 0.30) * (1.5 if rng.random() < 0.12 else 1.0) * estilo["gaps"]
            mag_br = min(mag_br, 0.22 * min(segmentos[_i - 1]["dt"], segmentos[_i]["dt"]))
            border_plans.append(("gap", mag_br))
        elif u_br < 0.65:
            border_plans.append(("overlap", rng.uniform(0.02, 0.12)))
        else:
            border_plans.append(("meet", 0.0))
    draw_ranges = []
    for _i, _seg in enumerate(segmentos):
        type_l, mag_l = border_plans[_i]
        type_r, mag_r = border_plans[(_i + 1) % n_seg]
        inset_l = mag_l / 2 if type_l == "gap" else (-mag_l if type_l == "overlap" else 0.0)
        inset_r = mag_r / 2 if type_r == "gap" else (-mag_r if type_r == "overlap" else 0.0)
        draw_ranges.append((_seg["theta_start"] + inset_l, _seg["theta_end"] - inset_r))

    # Hinchazones del stroke donde el pincel se detiene: al apoyar (inicio) y
    # en el concept principal. Son la "mass" del racimo, integradas en el
    # ancho del anillo (sin bolas separadas tipo cuentas).
    i_main = int(np.argmax([seg["weight"] for seg in segmentos]))
    swellings = [(draw_ranges[0][0], 0.16, 2.4)]
    if i_main != 0:
        swellings.append((segmentos[i_main]["theta_mid"], 0.22, 2.8))
    else:
        swellings[0] = (swellings[0][0], 0.22, 2.8)

    def radius_vector(theta):
        r = np.full(theta.shape, float(R))
        for k, (amp, fase) in enumerate(zip(amps, fases), start=1):
            r = r + amp * np.sin(k * theta + fase)
        return r

    def radius_scalar(theta):
        r = float(R)
        for k, (amp, fase) in enumerate(zip(amps, fases), start=1):
            r += amp * math.sin(k * theta + fase)
        return r

    mids_rel = np.array([seg["rel_mid"] for seg in segmentos], dtype=float)
    anchos = np.array([seg["target_width"] for seg in segmentos], dtype=float)
    mids_ext = np.concatenate(([mids_rel[-1] - 2.0 * math.pi], mids_rel, [mids_rel[0] + 2.0 * math.pi]))
    widths_ext = np.concatenate(([anchos[-1]], anchos, [anchos[0]]))

    def width_vector(theta):
        phi = (theta - origin_angle) % (2.0 * math.pi)
        idx = np.clip(np.searchsorted(mids_ext, phi, side="right") - 1, 0, len(mids_ext) - 2)
        span = mids_ext[idx + 1] - mids_ext[idx]
        t = np.where(span > 0, (phi - mids_ext[idx]) / np.where(span > 0, span, 1.0), 0.0)
        t_smooth = t * t * (3.0 - 2.0 * t)
        w = widths_ext[idx] * (1.0 - t_smooth) + widths_ext[idx + 1] * t_smooth
        # Modulacion de baja frecuencia (k=1,2): la pressure del pincel varia
        # por cuadrantes/arcos largos, no en swellings cortos tipo salchicha.
        modulacion = (
            1.0
            + 0.16 * np.sin(theta + phase_mod[0])
            + 0.10 * np.sin(2.0 * theta + phase_mod[1])
        )
        w = w * modulacion
        for bcenter, bsigma, bfactor in swellings:
            bdist = (theta - bcenter + math.pi) % (2.0 * math.pi) - math.pi
            w = w * (1.0 + (bfactor - 1.0) * np.exp(-0.5 * (bdist / bsigma) ** 2))
        return np.clip(w * global_pressure, 5.0, 85.0) * escala

    # UNA sola hebra primaria por arco: sin hebras satelite ni hairlines
    # decorativas. Toda line paralela visible debe codificar una regla del
    # codex (3/7/1...), porque el logograma tiene que poder traducirse: una
    # hebra aleatoria se confundiria con una regla de pluralidad/conjuncion.

    # Trazo primario por segmentos: cada concept es un arco de pincel con
    # extremos ahusados (levantada), separado por gaps/solapes segun plan.
    for i_seg, seg in enumerate(segmentos):
        a0, a1 = draw_ranges[i_seg]
        dt_draw = a1 - a0
        if dt_draw <= 0.01:
            continue
        n_primary = int(max(48, min(2400, dt_draw * R * 0.85)))
        seg_theta = np.linspace(a0, a1, n_primary + 1)
        seg_prog = np.linspace(0.0, 1.0, n_primary + 1)
        taper_zone = 0.22 * min(1.0, dt_draw / 1.5)
        env_l = np.clip(seg_prog / taper_zone, 0.0, 1.0)
        env_l = env_l * env_l * (3.0 - 2.0 * env_l)
        env_r = np.clip((1.0 - seg_prog) / taper_zone, 0.0, 1.0)
        env_r = env_r * env_r * (3.0 - 2.0 * env_r)
        floor_l = {"gap": 0.08, "meet": 0.75, "overlap": 0.85}[border_plans[i_seg][0]]
        floor_r = {"gap": 0.08, "meet": 0.75, "overlap": 0.85}[border_plans[(i_seg + 1) % n_seg][0]]
        taper_factor = np.minimum(
            floor_l + (1.0 - floor_l) * env_l ** 0.8,
            floor_r + (1.0 - floor_r) * env_r ** 0.8,
        )
        seg_radii = radius_vector(seg_theta)
        seg_points = [
            (cx + r * math.cos(a), cy + r * math.sin(a))
            for r, a in zip(seg_radii, seg_theta)
        ]
        draw_brush_stroke(
            draw, seg_points, width_vector(seg_theta) * taper_factor,
            seed=render_seed + 12345 + i_seg * 131, jitter=0.035,
        )
        # Synthetic word lexicon: a 4-slot ternary glyph (dot / radial tick /
        # crescent) for this concept's root word, drawn in the lane just inside
        # the arc. Slots leave a gap at the arc midpoint so rule features
        # anchored at theta_mid (R2, R10, R13, R17, R18, R21, R22, R25) stay clear.
        if not os.environ.get("HEPTAPOD_NO_WORD_GLYPHS"):
            word_glyphs.draw_word_glyph(
                draw, cx, cy, R, (a0 + a1) / 2.0, seg["root_word"],
                seed=_seed32(seg["root_seed"] + i_seg),
            )

    # Sin puentes ni latigos decorativos en los gaps: el vacio entre arcos
    # separa concepts y debe leerse limpio para poder traducir.

    # Dedos del racimo en los dos sitios donde el pincel se detiene (inicio
    # del stroke y concept principal): la MASA es la hinchazon del propio
    # anillo (swellings en width_vector), aqui solo van los dedos.
    finger_sites = {0: ((5, 8), 0.9), i_main: ((8, 13), 0.9)}
    for i, seg in enumerate(segmentos):
        if i not in finger_sites:
            continue
        spines_n, len_f = finger_sites[i]
        theta_pool = draw_ranges[i][0] if i == 0 else seg["theta_mid"]
        pool_radius = R * (0.018 + 0.010 * seg["weight"]) * estilo["pools"]
        pool_radius = min(pool_radius, seg["target_width"] * escala * 1.15) * (1.6 if i == i_main else 1.0)
        draw_ink_pool(
            draw, cx, cy, radius_scalar(theta_pool), theta_pool,
            pool_radius, _seed32(seg["root_seed"] * 7 + 7919),
            spines=spines_n, spine_length=len_f, with_mass=False,
            orientation="parallel" if seg.get("role") == "subject" else ("perpendicular" if seg.get("role") == "object" else ""),
        )


def apply_arrival_ink_texture(img_pil, seed):
    """Photographic squid ink: organic warp + fraying + irregular bleed.

    1. Domain warp with smooth noise fields (the stroke stops being a
       perfect circle without breaking: displacement is continuous).
    2. Edge fraying: noise only in the edge band, core intact.
    3. Dry-brush bites only in thick zones.
    4. Minimal antialiasing measured on the natives (edge transition
       ~1.7px at 3300, solid black core, pure white): a single light
       blur in darken mode. No multi-scale bleed (that blurred things).
    """
    arr = np.array(img_pil.convert("L"), dtype=np.float32)
    ink = np.clip((255.0 - arr) / 255.0, 0.0, 1.0)
    h, w = ink.shape
    k = h / 1024.0  # escala respecto al canvas de diseno (sigmas/amplitudes en px)
    rng = np.random.default_rng(_seed32(seed))

    def _ajustar(f):
        if f.shape == (h, w):
            return f
        f = f[:h, :w]
        ph, pw = h - f.shape[0], w - f.shape[1]
        if ph > 0 or pw > 0:
            f = np.pad(f, ((0, max(ph, 0)), (0, max(pw, 0))), mode="edge")
        return f

    def field(sigma_px):
        """Ruido soft normalizado; los fields grandes se generan a resolucion
        reducida y se amplian (son fields lentos: mismo aspecto, mucho mas
        barato a 3300x3300 que un gaussian_filter de sigma 50 a plena res)."""
        if sigma_px >= 24:
            reduction = 8
        elif sigma_px >= 10:
            reduction = 4
        elif sigma_px >= 5:
            reduction = 2
        else:
            reduction = 1
        hh, ww = max(8, h // reduction), max(8, w // reduction)
        n = gaussian_filter(rng.normal(0, 1, (hh, ww)).astype(np.float32), sigma_px / reduction)
        n = n / (float(np.std(n)) + 1e-6)
        if reduction > 1:
            n = zoom(n, reduction, order=1)
        return _ajustar(n).astype(np.float32)

    def scaled_blur(fuente, sigma_px):
        """Blur grande a 1/4 de resolucion (halos: el detalle fino sobra)."""
        reduction = 4
        hh, ww = (h // reduction) * reduction, (w // reduction) * reduction
        rec = fuente[:hh, :ww].reshape(hh // reduction, reduction, ww // reduction, reduction).mean(axis=(1, 3))
        b = gaussian_filter(rec, sigma_px / reduction)
        return _ajustar(zoom(b, reduction, order=1)).astype(np.float32)

    # 1) Warp continuo.
    dx = field(16 * k) * 1.4 * k + field(4 * k) * 0.5 * k
    dy = field(16 * k) * 1.4 * k + field(4 * k) * 0.5 * k
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    warped = map_coordinates(ink, [yy + dy, xx + dx], order=1, mode="constant", cval=0.0, prefilter=False)
    del dx, dy, yy, xx, ink

    # 2) Desflecado de bordes.
    b1 = gaussian_filter(warped, 1.1 * k)
    edge_band = np.clip(b1 * (1.0 - b1) * 4.0, 0.0, 1.0)
    ink = np.clip(warped + edge_band * (field(1.6 * k) * 0.06 + field(9 * k) * 0.08), 0.0, 1.0)
    del b1, edge_band

    # 3) Mordidas secas en zonas gruesas.
    thick = np.clip((scaled_blur(warped, 4 * k) - 0.80) / 0.20, 0.0, 1.0)
    del warped
    dry_brush = np.clip((field(2.0 * k) - 2.4) / 1.2, 0.0, 1.0)
    ink = np.clip(ink - 0.15 * dry_brush * thick, 0.0, 1.0)
    del thick, dry_brush

    # 4) Antialiasing minimo en modo oscurecer (nucleo nunca se lava).
    halo_mod = np.clip(1.0 + 0.25 * field(20 * k), 0.75, 1.25)
    fine = gaussian_filter(ink, sigma=0.12 * k)
    combined = np.maximum(ink, 0.9 * fine * halo_mod)
    combined = np.clip(combined, 0.0, 1.0) * 255.0
    del fine, halo_mod

    near_ink = ink > 0.05
    output = 255.0 - combined
    del combined, ink
    noise = rng.normal(0, 1, (h, w)).astype(np.float32)
    output[near_ink] += noise[near_ink] * 1.5
    output[~near_ink] += noise[~near_ink] * 0.6
    return Image.fromarray(np.clip(output, 0, 255).astype(np.uint8))


def _normalize_blueprint(blueprint, human_phrase):
    """Valida el blueprint de la IA; si viene vacio, usa las words de la phrase."""
    concepts_in = blueprint.get("concepts", []) if isinstance(blueprint, dict) else []
    if not isinstance(concepts_in, list):
        concepts_in = []

    output = []
    for c in concepts_in:
        if not isinstance(c, dict):
            continue
        root = str(c.get("root_word") or c.get("root") or "concept").strip().lower() or "concept"
        try:
            weight = float(c.get("weight", 1))
        except (TypeError, ValueError):
            weight = 1.0
        weight = min(3.0, max(1.0, weight))
        rules = []
        for rid in c.get("rule_ids", []) or []:
            try:
                rid = int(rid)
            except (TypeError, ValueError):
                continue
            if 1 <= rid <= 25 and rid not in rules:
                rules.append(rid)
        role_raw = str(c.get("role") or c.get("role") or "").strip().lower()
        role = "subject" if role_raw in ("subject", "sujeto", "actor") else (
            "object" if role_raw in ("object", "objeto", "patient") else ""
        )
        output.append({"root_word": root, "weight": weight, "rule_ids": rules, "role": role})
        if len(output) >= 12:
            break

    if not output:
        words = [
            p.strip(".,;:!?¿¡\"'()[]{}")
            for p in str(human_phrase or "").split()
        ]
        words = [p for p in words if p]
        if not words:
            words = ["concept"]
        for i, word in enumerate(words[:6]):
            output.append(
                {"root_word": word.lower(), "weight": 2.0 if i == 0 else 1.0, "rule_ids": [], "role": ""}
            )
    return output


TONE_STYLES = {
    "soft": {"pressure": 0.82, "pools": 0.85, "gaps": 0.75, "waviness": 0.8},
    "neutral": {"pressure": 1.0, "pools": 1.0, "gaps": 1.0, "waviness": 1.0},
    "intense": {"pressure": 1.22, "pools": 1.25, "gaps": 1.25, "waviness": 1.15},
}


_CANONICAL_CATALOG = None
_CANONICAL_LIST = []


def _canonical_key(phrase):
    return "".join(c for c in str(phrase or "").lower() if c.isalnum())


def _load_canonicals():
    global _CANONICAL_CATALOG, _CANONICAL_LIST
    if _CANONICAL_CATALOG is None:
        _CANONICAL_CATALOG = {}
        _CANONICAL_LIST = []
        try:
            with open(CANONICALS_FILE, "r", encoding="utf-8") as f:
                lista = json.load(f)
            _CANONICAL_LIST = lista
            for t in lista:
                for k in t.get("keys", []):
                    _CANONICAL_CATALOG.setdefault(k, t)
        except (OSError, ValueError):
            pass
    return _CANONICAL_CATALOG


def list_canonicals():
    """All 22 templates (including duplicate-phrase ones)."""
    _load_canonicals()
    return list(_CANONICAL_LIST)


def find_canonical(phrase):
    """Canonical template for a known phrase, or None if it is new."""
    if not phrase:
        return None
    return _load_canonicals().get(_canonical_key(phrase))


def render_canonical(template, variation_seed=None, tone="neutral", size=3300, R=None):
    """Reproduces the exact structure of a known canonical logogram
    (polar profile extracted by extract_canonicals.py) redrawing it
    with an ink brush, with slight style variations per render: same
    translation always, never an identical stroke. The grammar is the
    canonical's (100% correct per the project); the tone only scales
    the radial thickness of the strokes within its structure.
    """
    if variation_seed is None:
        variation_seed = int.from_bytes(os.urandom(4), "little")
    base_seed = int(hashlib.md5(template["file"].encode("utf-8")).hexdigest()[:8], 16)
    render_seed = _seed32(base_seed + int(variation_seed) * 1013904223)
    rng = np.random.default_rng(render_seed)
    estilo = TONE_STYLES.get(str(tone).lower(), TONE_STYLES["neutral"])

    R = float(R) if R is not None else float(template["R_frac"]) * size
    R = max(50.0, min(float(R), (size / 2.0 - 12.0) / 1.42))
    # Supersampling x2: los sellos se rasterizan finos y se reducen con
    # Lanczos, eliminando el escalonado "crispy" de las diagonales.
    SS = 2
    R = R * SS
    cx = (size / 2.0 + float(template["center_rel"][0]) * size) * SS
    cy = (size / 2.0 + float(template["center_rel"][1]) * size) * SS

    n_rays = int(template["rays"])
    dtheta = 2.0 * math.pi / n_rays
    jit_r = _periodic_noise(rng, n_rays, 0.0022, sigma=6)
    jit_a = _periodic_noise(rng, n_rays, 0.0012, sigma=6)
    jit_rad = _periodic_noise(rng, n_rays, 0.05, sigma=4)

    img = Image.new("L", (size * SS, size * SS), 255)
    draw = ImageDraw.Draw(img)
    for i, runs in enumerate(template["profiles"]):
        if not runs:
            continue
        theta = i * dtheta + float(jit_a[i])
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        radial_scale = 1.0 + float(jit_r[i])
        for r0f, r1f in runs:
            cen_f = (r0f + r1f) / 2.0
            half_f = (r1f - r0f) / 2.0 * estilo["pressure"]
            r0 = (cen_f - half_f) * R * radial_scale
            r1 = (cen_f + half_f) * R * radial_scale
            if r1 < r0:
                r0, r1 = r1, r0
            stamp_radius = max(1.2, cen_f * R * dtheta * 0.72 * (1.0 + float(jit_rad[i])))
            n_steps = max(1, int((r1 - r0) / max(1.5, stamp_radius * 0.9)))
            for k in range(n_steps + 1):
                r = r0 + (r1 - r0) * (k / n_steps if n_steps else 0.0)
                radio = stamp_radius * (1.0 + float(rng.uniform(-0.03, 0.03)))
                _ink_stamp(draw, cx + r * cos_t, cy + r * sin_t, radio)

    # Barrido soft del centro: los dedos canonicos llegan a ~0.55R; solo se
    # limpia noise pegado al centro exacto.
    arr = np.array(img)
    yy, xx = np.ogrid[:size * SS, :size * SS]
    center_mask = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.50 * R) ** 2
    arr[center_mask] = 255
    img = Image.fromarray(arr).resize((size, size), Image.LANCZOS)

    return apply_arrival_ink_texture(img, render_seed % 100000)


def render_from_blueprint(blueprint, human_phrase="", size=3300, R=None, variation_seed=None, tone="neutral"):
    """Renderiza un blueprint sin Ollama.

    Misma phrase/blueprint => misma traduccion (concepts, pesos, rules y
    tipos de frontera fijos por seed de la phrase), pero stroke con
    variaciones leves de estilo en cada render (como escritura a mano):
    waviness, pressure, tamanos de pool y textura dependen de
    `variation_seed` (None = aleatoria) y del `tone`
    (soft/neutral/intense, solo estilo). La gramatica nunca varia.
    Salida nativa a size (3300 por defecto), lista para convivir con las
    fotos canonicas a su misma escala pero sin artefactos JPEG.
    Si la phrase es un canonico conocido, se reproduce su estructura exacta
    (ver render_canonical); si no, se usa el blueprint recibido.
    """
    template = find_canonical(human_phrase)
    if template is not None:
        return render_canonical(
            template, variation_seed=variation_seed, tone=tone, size=size, R=R
        )
    concepts = _normalize_blueprint(blueprint, human_phrase)

    # Por defecto size=3300 (canvas canonico) pero lossless: mayor calidad
    # que los JPEG nativos de ~400-950KB. R se escala con el canvas.
    # 1.40R + bleed/spikes deben caber en el canvas sin recorte.
    if R is None:
        R = 0.348 * size  # radio medido en los canonicos: ~356px a 1024
    R = max(50.0, min(float(R), (size / 2.0 - 12.0) / 1.42))
    escala = R / R_REF
    cx, cy = size // 2, size // 2

    seed_text = human_phrase or json.dumps(concepts, sort_keys=True, ensure_ascii=False)
    phrase_hash = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest(), 16)
    global_seed = _seed32(phrase_hash)
    origin_angle = (phrase_hash % 360) * (math.pi / 180.0)
    if variation_seed is None:
        variation_seed = int.from_bytes(os.urandom(4), "little")
    render_seed = _seed32(global_seed + int(variation_seed) * 1013904223)
    estilo = dict(TONE_STYLES.get(str(tone).lower(), TONE_STYLES["neutral"]))

    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)

    total_weight = sum(c["weight"] for c in concepts)
    segmentos = []
    angle_now = origin_angle
    rel_now = 0.0
    for c in concepts:
        delta_theta = (c["weight"] / total_weight) * (2.0 * math.pi)
        root_seed = int(hashlib.md5(c["root_word"].encode("utf-8")).hexdigest()[:8], 16)
        # Ancho por segmento sesgado a fino/medio con cola gruesa, como la
        # distribucion medida en los nativos (mediana ~26px, p90 ~85px @1024).
        u_width = (root_seed % 1000) / 1000.0
        target_width = 14.0 * (0.55 + 1.5 * u_width ** 1.5) * (0.85 + 0.15 * c["weight"])
        segmentos.append(
            {
                "root_word": c["root_word"],
                "weight": c["weight"],
                "rule_ids": c["rule_ids"],
                "role": c.get("role", ""),
                "theta_start": angle_now,
                "theta_end": angle_now + delta_theta,
                "theta_mid": angle_now + delta_theta / 2.0,
                "rel_start": rel_now,
                "rel_mid": rel_now + delta_theta / 2.0,
                "dt": delta_theta,
                "root_seed": root_seed,
                "target_width": min(40.0, max(10.0, target_width)),
            }
        )
        angle_now += delta_theta
        rel_now += delta_theta

    # 1) Arcos base segmentados: una hebra por concept, como los nativos.
    draw_base_ring(
        draw, cx, cy, R, segmentos, origin_angle, global_seed,
        render_seed=render_seed, estilo=estilo,
    )

    # 2) Reglas del codex por concept: unicos tentaculos/hebras (traducible).
    outer_rules = {4, 5, 8, 9, 11, 12, 14, 15, 19, 24}
    for seg in segmentos:
        root_seed = seg["root_seed"]
        t_mid = seg["theta_mid"]
        # Sin tentaculo root decorativo: todo tentaculo visible codifica una
        # regla del codex de ese concept. Asi el logograma se puede traducir.
        for r_id in seg["rule_ids"]:
            apply_polar_rule(draw, cx, cy, R, seg["theta_start"], seg["theta_end"], r_id, root_seed + r_id)

    # 3) Salpicadura fine sembrada alrededor del anillo (como en los originales).
    # Sin salpicadura aleatoria: toda gota/punto visible codifica una regla
    # (2/17/18...). La textura de ink sigue dando grano fotografico.

    # 4) Empty Center Law como barrido de seguridad: r < 0.72R siempre vacio.
    # Barrido a 0.735R: el warp de la textura despues mueve la ink ~±5px.
    arr = np.array(img)
    yy, xx = np.ogrid[:size, :size]
    center_mask = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.72 * R) ** 2
    arr[center_mask] = 255
    img = Image.fromarray(arr)

    return apply_arrival_ink_texture(img, render_seed % 100000)


def generate_logogram(human_phrase, file_name="test_logograma.png", tone="neutral", variation_seed=None):
    print(f"\nTranslating: '{human_phrase}'...")
    template = find_canonical(human_phrase)
    if template is not None:
        print(
            f"Canonical template found: {template['file']} "
            f"('{template['phrase']}') — reproducing its exact structure with slight variation."
        )
        img_final = render_canonical(
            template, variation_seed=variation_seed, tone=tone
        )
    else:
        blueprint = compile_phrase_with_ai(human_phrase)
        print("Semantic Blueprint:", json.dumps(blueprint, indent=2, ensure_ascii=False))
        img_final = render_from_blueprint(
            blueprint, human_phrase, tone=tone, variation_seed=variation_seed
        )
    output_path = os.path.join(OUTPUT_DIR, file_name)
    img_final.save(output_path)
    print(f"-> Saved Heptapod B logogram to: {output_path}")
    return output_path


if __name__ == "__main__":
    while True:
        phrase = input("\nEnter a human phrase to translate (or 'quit' to exit): ").strip()
        if phrase.lower() == "quit":
            break
        if not phrase:
            continue
        clean_name = "".join(c if c.isalnum() else "_" for c in phrase)[:30] + ".png"
        generate_logogram(phrase, clean_name)
