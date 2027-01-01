"""Servidor web local del Traductor Heptapod B (interfaz estilo Arrival).

Uso:  python servidor_web.py [port]     ->  http://127.0.0.1:8765

Terminal endpoint de traduccion (text -> logograma) con trabajos por
etapas (compilacion semantica con Ollama -> render -> analisis de rasgos),
y de analisis inverso (logograma -> candidates de la biblioteca, por
emparejamiento polar contra las templates canonicas).
Solo biblioteca estandar + las dependencias ya instaladas del proyecto.
"""
import os
import io
import re
import sys
import json
import math
import uuid
import threading
import base64
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image
from scipy import ndimage

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import heptapod_renderer as hr
from extract_canonicals import fit_center_1024
import model_runtime as mr

CARPETA_WEB = os.path.join(BASE_DIR, "web")
CARPETA_SALIDA = hr.OUTPUT_DIR
CARPETA_CANON = os.path.join(BASE_DIR, "Canonical_Heptapod")

JOBS = {}
JOBS_LOCK = threading.Lock()
_RASTER_CACHE = {}


def _key(phrase):
    return hr._canonical_key(phrase)


# ---------------------------------------------------------------- rasgos
def _square_1024(img_pil, threshold=160):
    """Imagen llevada a 1024x1024 con padding blanco (sin deformar la
    relacion de aspecto, para que un upload no-square no se aplaste).
    Devuelve (ink, ox, oy, nw, nh): (ox, oy, nw, nh) es el recuadro donde
    vive la image original dentro del square."""
    gray = img_pil.convert("L")
    w, h = gray.size
    esc = 1024 / max(w, h)
    nw, nh = max(1, round(w * esc)), max(1, round(h * esc))
    canvas = Image.new("L", (1024, 1024), 255)
    ox, oy = (1024 - nw) // 2, (1024 - nh) // 2
    canvas.paste(gray.resize((nw, nh), Image.LANCZOS), (ox, oy))
    return np.array(canvas) < threshold, ox, oy, nw, nh


def _neighbors8(img):
    p = np.pad(img.astype(np.int32), 1)
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
            p[1:-1, :-2] + p[1:-1, 2:] +
            p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:])


def _skeletonize(img):
    """Adelgazamiento de Zhang-Suen (vectorizado): la line media del trazo."""
    def sub(im, paso):
        p = np.pad(im, 1)
        P2 = p[:-2, 1:-1]; P3 = p[:-2, 2:]; P4 = p[1:-1, 2:]; P5 = p[2:, 2:]
        P6 = p[2:, 1:-1]; P7 = p[2:, :-2]; P8 = p[1:-1, :-2]; P9 = p[:-2, :-2]
        seq = [P2, P3, P4, P5, P6, P7, P8, P9]
        B = sum(s.astype(np.int32) for s in seq)
        A = np.zeros(im.shape, dtype=np.int32)
        for i in range(8):
            A += ((seq[i] == 0) & (seq[(i + 1) % 8] == 1)).astype(np.int32)
        if paso == 1:
            cond = ((P2 & P4 & P6) == 0) & ((P4 & P6 & P8) == 0)
        else:
            cond = ((P2 & P4 & P8) == 0) & ((P2 & P6 & P8) == 0)
        mark = im & (B >= 2) & (B <= 6) & (A == 1) & cond
        out = im.copy()
        out[mark] = False
        return out

    im = img.copy()
    for _ in range(600):
        antes = int(im.sum())
        im = sub(im, 1)
        im = sub(im, 2)
        if int(im.sum()) == antes:
            break
    return im


def _prune_endpoints(skel, iters=12):
    """Borra los espolones cortos del contorno rugoso de la pincelada sin
    comerse las puntas de verdad (dedos/goteos largos)."""
    im = skel.copy()
    for _ in range(iters):
        ends = im & (_neighbors8(im) == 1)
        if not ends.any():
            break
        im[ends] = False
    return im


def extract_features(img_pil):
    """Puntos de rasgo como los de la pelicula: NO una cadena de points por
    rayo, sino rasgos del trazo — puntas de dedos/goteos (endpoints del
    skeleton), bifurcaciones, centros de las masses de ink (maximos de
    la distancia al edge) y points del eje del trazo espaciados de forma
    uniforme, con supresion de minimo-distancia entre ellos. Coordenadas
    como fraccion (0..1, 0..1) del recuadro tal como se muestra."""
    ink, ox, oy, nw, nh = _square_1024(img_pil, threshold=160)
    if not ink.any():
        return [], [0.5, 0.5]
    cx, cy, r_fit = fit_center_1024(ink)
    center = [round(float(min(1.0, max(0.0, (cx - ox) / nw))), 4),
              round(float(min(1.0, max(0.0, (cy - oy) / nh))), 4)]
    # Todo lo geometrico escala con el tamano del glifo dentro del cuadro,
    # no con el cuadro: un upload apaisado lleva el glifo mas pequeno.
    esc_g = r_fit / 355.0
    esp = float(min(56.0, max(16.0, 48.0 * esc_g)))
    prune = int(max(3, min(12, round(12 * esc_g))))
    ys, xs = np.where(ink)
    y0, y1 = max(0, int(ys.min()) - 4), min(1024, int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(1024, int(xs.max()) + 5)
    crop = ink[y0:y1, x0:x1]
    # Componentes conexas: por debajo del piso de ruido son grano JPEG /
    # moteado del pincel, NO rasgos — se ignoran por completo (antes se
    # marcaban como points y flotaban en zonas vacias al azar).
    lab_i, ni = ndimage.label(ink, structure=np.ones((3, 3)))
    areas = np.bincount(lab_i.ravel(), minlength=ni + 1) if ni else np.zeros(1)
    a_min = 150.0 * esc_g ** 2
    big_mask = (areas >= a_min)[lab_i]
    big_crop = big_mask[y0:y1, x0:x1]
    body = crop & big_crop
    edt = ndimage.distance_transform_edt(crop)
    skel = _prune_endpoints(_skeletonize(body), prune)
    nc = _neighbors8(skel)
    ends = [(float(y + y0), float(x + x0))
            for y, x in np.argwhere(skel & (nc == 1))]
    jmask = skel & (nc >= 3)
    lab_j, nj = ndimage.label(jmask, structure=np.ones((3, 3)))
    juncs = []
    if nj:
        for (jyy, jxx) in ndimage.center_of_mass(jmask, lab_j, range(1, nj + 1)):
            juncs.append((float(jyy + y0), float(jxx + x0)))
    droplets = []
    if ni:
        large_ones = [k for k in range(1, ni + 1) if areas[k] >= 400.0 * esc_g ** 2]
        if large_ones:
            dist_big = ndimage.distance_transform_edt(~np.isin(lab_i, large_ones))
            objs = ndimage.find_objects(lab_i)
            for k in range(1, ni + 1):
                if areas[k] < a_min or areas[k] >= 400.0 * esc_g ** 2:
                    continue
                sl = objs[k - 1]
                dmin = float(dist_big[sl][lab_i[sl] == k].min())
                if dmin < 10.0 * esc_g:
                    continue  # pegado al trazo: no es una gota suelta
                h = sl[0].stop - sl[0].start
                w = sl[1].stop - sl[1].start
                if areas[k] / max(1, h * w) < 0.5:
                    continue  # alargado/irregular: trozo, no gota
                gyy, gxx = ndimage.center_of_mass(ink, lab_i, k)
                droplets.append((float(gyy), float(gxx)))
    chosen = []

    def try_add(y, x, min_d):
        if chosen:
            a = np.asarray(chosen)
            if ((a[:, 0] - y) ** 2 + (a[:, 1] - x) ** 2 < min_d * min_d).any():
                return False
        chosen.append((y, x))
        return True

    # Distancia minima entre points del eje/masses (escala con el glifo)
    for (y, x) in ends:          # puntas de dedos y goteos, primero
        try_add(y, x, max(10.0, esp * 0.45))
    for (y, x) in juncs:         # bifurcaciones
        try_add(y, x, esp)
    skys, skxs = np.where(skel)
    for idx in np.argsort(-edt[skys, skxs]):   # centros de masses, luego eje
        try_add(float(skys[idx] + y0), float(skxs[idx] + x0), esp)
    for (y, x) in droplets:         # droplets sueltas de verdad (redonda y apartada)
        try_add(y, x, max(14.0, esp * 0.62))
    points = []
    for (y, x) in chosen:
        fx, fy = (x - ox) / nw, (y - oy) / nh
        if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
            points.append([round(float(fx), 4), round(float(fy), 4)])
    return points, center


def _polar_raster(profiles, rays=720, bins=96):
    match = np.zeros((rays, bins), dtype=bool)
    for i, runs in enumerate(profiles):
        for r0, r1 in runs:
            b0 = max(0, int((r0 - 0.55) / 0.95 * bins))
            b1 = min(bins, int((r1 - 0.55) / 0.95 * bins) + 1)
            if b1 > b0:
                match[i, b0:b1] = True
    return match


def _image_profile(img_pil):
    ink, _ox, _oy, _nw, _nh = _square_1024(img_pil, threshold=128)
    cx, cy, R = fit_center_1024(ink)
    rs = R * np.linspace(0.55, 1.50, 400)
    profiles = []
    for t in np.linspace(0, 2 * np.pi, 720, endpoint=False):
        xs_ = np.clip((cx + rs * np.cos(t)).astype(int), 0, 1023)
        ys_ = np.clip((cy + rs * np.sin(t)).astype(int), 0, 1023)
        col = ink[ys_, xs_]
        d = np.diff(np.concatenate(([0], col.view(np.int8), [0])))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        runs = []
        for a, b in zip(starts, ends):
            r0, r1 = float(rs[a] / R), float(rs[b - 1] / R)
            if r1 - r0 >= 0.004:
                runs.append([round(r0, 4), round(r1, 4)])
        profiles.append(runs)
    return profiles


def _library_scores(perfiles_up):
    """IoU polar contra cada template canonica (con busqueda de rotacion)."""
    up = _polar_raster(perfiles_up)
    templates = hr.list_canonicals()
    seen = {}
    for t in templates:
        arch = t["file"]
        if arch in seen:
            continue
        if arch not in _RASTER_CACHE:
            _RASTER_CACHE[arch] = _polar_raster(t["profiles"])
        tpl = _RASTER_CACHE[arch]
        best = 0.0
        for roll in range(0, 720, 20):
            u = np.roll(up, roll, axis=0)
            inter = np.logical_and(u, tpl).sum()
            union = np.logical_or(u, tpl).sum()
            if union:
                best = max(best, float(inter / union))
        seen[arch] = {"phrase": t["phrase"], "file": arch, "score": round(best * 100, 1)}
    return sorted(seen.values(), key=lambda d: -d["score"])


# ---------------------------------------------------------------- trabajos
def _translate_job(job_id, text, tone, engine="auto"):
    job = JOBS[job_id]

    def upd(**kw):
        with JOBS_LOCK:
            job.update(kw)

    try:
        template = hr.find_canonical(text)
        if template is not None:
            upd(blueprint={"canonical": template["file"], "concepts": []},
                engine="canonical template")
            upd(status="rendering")
            img = hr.render_canonical(template, tone=tone)
        else:
            upd(status="compiling")
            blueprint = None
            used_engine = ""
            # Local t5-small semantic compiler first (unless the LLM is forced).
            # 'auto' only trusts t5 when every word is in its training vocabulary —
            # t5 was fine-tuned on the synthetic template grammar, so arbitrary
            # sentences ("I am fine") would get garbled blueprints from it.
            if engine in ("auto", "model"):
                if engine == "model" or mr.in_t5_domain(text):
                    bp = mr.compile_local(text)
                    if bp is not None:
                        blueprint = bp
                        used_engine = "t5-small local model"
            if blueprint is None:
                # Fallback (or forced): qwen2.5:14b via Ollama at temperature 0.
                upd(engine="qwen2.5:14b LLM (compiling…)")
                blueprint = hr.compile_phrase_with_ai(text)
                used_engine = "qwen2.5:14b LLM"
            upd(blueprint=blueprint, engine=used_engine, status="rendering")
            render_seed = int.from_bytes(os.urandom(4), "little")
            img = hr.render_from_blueprint(blueprint, text, tone=tone,
                                           variation_seed=render_seed)
            # 1024 twin for the word reader (slot CNN was trained on 1024 renders;
            # at 3300 the brush jitter makes the word marks subtly different).
            words_img = hr.render_from_blueprint(blueprint, text, size=1024, tone=tone,
                                                 variation_seed=render_seed)
        nombre = f"web_{job_id}.png"
        img.save(os.path.join(CARPETA_SALIDA, nombre))
        upd(status="analyzing")
        points, center = extract_features(img)
        # La biblioteca habla en FRASES completas, nunca en palabras sueltas:
        # el primer candidato es siempre la phrase traducida entera, y el resto
        # son las phrases completas mas parecidas de la biblioteca canonica.
        candidates = [{"text": text.upper(),
                       "score": 98 if template is not None else 92}]
        try:
            ranking = _library_scores(_image_profile(img))[:5]
        except Exception:  # noqa: BLE001 - la phrase principal ya va arriba
            ranking = []
        for resp in ranking:
            if _key(resp["phrase"]) == _key(text):
                continue
            candidates.append({"text": resp["phrase"].upper(),
                               "score": int(round(resp["score"]))})
        # Model readback: the fine-tuned CLIP encoder reads the generic render
        # (canonical template renders are out-of-distribution for it -> skip).
        readback = None
        if template is None:
            try:
                readback = mr.vision_analyze(img, include_neighbors=False)
            except Exception as e:  # noqa: BLE001 - readback is best effort
                readback = {"error": f"{type(e).__name__}: {e}"}
        # Per-arc word reader (slot CNN): reads the synthetic word glyphs from
        # the generic render only (canonical templates have no word-glyph lane).
        words = None
        if template is None:
            try:
                words = mr.words_decode(words_img)
            except Exception as e:  # noqa: BLE001 - reader is best effort
                words = {"error": f"{type(e).__name__}: {e}"}
        # LLM decoder (qwen3.5:9b): the app's main decoder reads the logogram,
        # grounded with the calibrated measurements above.
        llm = None
        try:
            ground_words = None
            if template is not None:
                meas = ("RULES: not available for this image (canonical template; no codex-rule measurement) "
                        "-> set rules to [].\n"
                        f"LIBRARY PHRASE CANDIDATES (best first): '{template['phrase']}' (100%)")
            else:
                meas = mr.measurements_from_readback(readback, words=words)
                ground_words = [w["word"] for w in ((words or {}).get("words") or [])
                                if isinstance(w, dict) and w.get("word")]
            llm = mr.llm_decode(img, meas, ground_words=ground_words)
        except Exception as e:  # noqa: BLE001 - decoder is best effort
            llm = {"error": f"{type(e).__name__}: {e}"}
        upd(status="done", image=f"/img/{nombre}", features=points, center=center,
            candidates=candidates, readback=readback, llm=llm, words=words)
    except Exception as e:  # noqa: BLE001 - se muestra en la UI
        upd(status="error", error=f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _archivo(self, fs_path, ctype):
        try:
            with open(fs_path, "rb") as f:
                body = f.read()
        except OSError:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _body_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._archivo(os.path.join(CARPETA_WEB, "index.html"), "text/html; charset=utf-8")
        if path == "/api/gallery":
            list = hr.list_canonicals()
            list.sort(key=lambda t: t["file"])
            return self._json([{"file": t["file"], "phrase": t["phrase"]} for t in list])
        match = re.match(r"^/api/job/([0-9a-f]+)$", path)
        if match:
            with JOBS_LOCK:
                job = JOBS.get(match.group(1))
            if job is None:
                return self._json({"error": "job no encontrado"}, 404)
            return self._json(job)
        match = re.match(r"^/img/([^/]+)$", path)
        if match:
            return self._archivo(os.path.join(CARPETA_SALIDA, os.path.basename(match.group(1))), "image/png")
        match = re.match(r"^/canonical/([^/]+)$", path)
        if match:
            return self._archivo(os.path.join(CARPETA_CANON, os.path.basename(match.group(1))), "image/jpeg")
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/job":
            data = self._body_json()
            text = str(data.get("text") or "").strip()
            tone = str(data.get("tone") or "neutral").lower()
            engine = str(data.get("engine") or "auto").lower()
            if engine not in ("auto", "model", "llm"):
                engine = "auto"
            if not text:
                return self._json({"error": "text empty"}, 400)
            job_id = uuid.uuid4().hex[:12]
            with JOBS_LOCK:
                JOBS[job_id] = {"id": job_id, "status": "compiling", "text": text,
                                "engine": engine}
            threading.Thread(target=_translate_job, args=(job_id, text, tone, engine), daemon=True).start()
            return self._json({"id": job_id}, 201)
        if path == "/api/analyze":
            data = self._body_json()
            try:
                if data.get("file"):
                    nombre = os.path.basename(str(data["file"]))
                    img = Image.open(os.path.join(CARPETA_CANON, nombre))
                elif data.get("image"):
                    b64 = str(data["image"]).split(",", 1)[-1]
                    img = Image.open(io.BytesIO(base64.b64decode(b64)))
                else:
                    return self._json({"error": "sin image"}, 400)
            except Exception as e:  # noqa: BLE001
                return self._json({"error": f"image invalida: {e}"}, 400)
            points, center = extract_features(img)
            profiles = _image_profile(img)
            ranking = _library_scores(profiles)[:6]
            # Model readback: fine-tuned CLIP encoder predicts rules + nearest phrases.
            # If the polar matcher is confident this is a library/canonical image,
            # the rule head is out-of-distribution (trained on generated logograms)
            # -> flag it so the UI hides the bogus rule chips, keeps the neighbours.
            model_read = None
            try:
                model_read = mr.vision_analyze(img)
                if model_read is not None and ranking and ranking[0]["score"] >= 70:
                    model_read["rules_ood"] = True
            except Exception as e:  # noqa: BLE001 - readback is best effort
                model_read = {"error": f"{type(e).__name__}: {e}"}
            # Per-arc word reader: only for non-library images (canonical images
            # have no synthetic word-glyph lane -> would give spurious clusters).
            words = None
            try:
                if not (ranking and ranking[0]["score"] >= 70):
                    words = mr.words_decode(img)
            except Exception as e:  # noqa: BLE001 - reader is best effort
                words = {"error": f"{type(e).__name__}: {e}"}
            # LLM decoder (qwen3.5:9b) — main decoder for image analysis.
            llm = None
            try:
                # Library phrase candidates only make sense for library-form
                # images; a synthetic render (word glyphs found, polar match
                # low) is a novel logogram -> no phrase candidate.
                is_library = bool(ranking and ranking[0]["score"] >= 70)
                meas = mr.measurements_from_readback(
                    model_read, polar=ranking if is_library else None, words=words)
                ground_words = None if is_library else [
                    w["word"] for w in ((words or {}).get("words") or [])
                    if isinstance(w, dict) and w.get("word")]
                llm = mr.llm_decode(img, meas, ground_words=ground_words)
            except Exception as e:  # noqa: BLE001 - decoder is best effort
                llm = {"error": f"{type(e).__name__}: {e}"}
            return self._json({
                "features": points, "center": center,
                "candidates": [{"text": resp["phrase"].upper(), "score": int(round(resp["score"]))} for resp in ranking],
                "phrase": ranking[0]["phrase"] if ranking and ranking[0]["score"] >= 40 else None,
                "ranking": ranking,
                "model": model_read,
                "llm": llm,
                "words": words,
            })
        return self._json({"error": "not found"}, 404)


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Traductor Heptapod B en http://127.0.0.1:{port}  (Ctrl+C para parar)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
