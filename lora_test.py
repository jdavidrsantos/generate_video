"""Side-by-side LoRA test for the Wan 2.2 clips. Runs ON the GPU pod.

Makes every scene with every variant (same picture, same seed, production's
Action-style settings) and writes index.html, which plays them in sync.

  python /lora_test.py --scenes scenes.json              # the whole test
  python /lora_test.py --scenes scenes.json --dry-run    # only list the clips
  python /lora_test.py --scenes scenes.json --frames 81  # 5 s clips, not 3 s
  python /lora_test.py --scenes scenes.json --variants actual,slowmo+pelea_0.8

"a+b" combines variants. Clips already made are skipped, so a stopped test
continues where it was. Nothing is uploaded: the clips stay in --out.

scenes.json: see lora_test_scenes.example.json. "extra_loras" there adds LoRAs
whose files you put in ComfyUI's models/loras.
"""

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

HANDLER_PATH = os.getenv("HANDLER_PATH", "/handler.py")
WORKFLOW = os.getenv("WAN_WORKFLOW", "/new_Wan22_api.json")
LORA_DIR = os.getenv("LORA_DIR", "/ComfyUI/models/loras")
COMFY_MAIN = os.getenv("COMFY_MAIN", "/ComfyUI/main.py")
HF = "https://huggingface.co/"

# The wording and settings the Video Director sends for an Action clip
# (video-director-action.ts, video-orchestrator.service.ts).
ACTION_MOTION = (
    " Fast-paced action film at real-time speed: quick, urgent movement with natural physics, "
    "already moving from the first frame. The camera keeps up at high speed. The character stays "
    "whole inside the frame, at the same distance from the lens, and the face, outfit and colors "
    "stay exactly as in the image.")
NEGATIVE = (
    "slow motion, slow-mo, floating, static, still picture, extra limbs, "
    "static, frozen frame, still picture, stiff motion, slow motion, bad quality, worst quality, distorted, deformed, text, watermark, mutated, ugly, glitch, artifacts, blurry, low resolution, extra fingers, missing limbs, changed face, different person, changed outfit, extra people, a stranger entering the frame, hands reaching into the frame, talking, speaking, lip movement, moving mouth, mouth opening and closing, an object flying into the camera, the lens covered by an object")

SLOWMO = "rzgar/Wan2.2_I2V_LightX2V_Slow-Mo_Fix/resolve/main/"
NEW_LIGHTNING = SLOWMO + "Wan_2_2_I2V_lightx2v_Distill_260412_rank_128_fp16/"
# file name in models/loras -> where it comes from (both repos: Apache 2.0)
DOWNLOADS = {
    "wan2.2_i2v_lightx2v_motion_fix_high.safetensors":
        HF + SLOWMO + "wan2.2_i2v_lightx2v_motion_fix_high.safetensors",
    "wan2.2_i2v_lightx2v_motion_fix_low.safetensors":
        HF + SLOWMO + "wan2.2_i2v_lightx2v_motion_fix_low.safetensors",
    "Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_260412_rank_128_fp16.safetensors":
        HF + NEW_LIGHTNING + "Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_260412_rank_128_fp16.safetensors",
    "Wan_2_2_I2V_A14B_LOW_lightx2v_4step_lora_260412_rank_128_fp16.safetensors":
        HF + NEW_LIGHTNING + "Wan_2_2_I2V_A14B_LOW_lightx2v_4step_lora_260412_rank_128_fp16.safetensors",
    "wan2.1-fight.safetensors":
        HF + "joyfox/Wan2.1-Fight-LoRA/resolve/main/wan2.1-fight.safetensors",
}


def base_variants():
    """base: the pair in Lightning's slot (absent: production's; None: no
    Lightning, full sampling). loras: (high, low, weight) added on top."""
    variants = {
        "actual": {"label": "Actual (producción)"},
        "slowmo": {"label": "Slow-Mo Fix (reemplaza a Lightning)", "base": (
            "wan2.2_i2v_lightx2v_motion_fix_high.safetensors",
            "wan2.2_i2v_lightx2v_motion_fix_low.safetensors")},
        "lightning_nuevo": {"label": "Lightning 260412 (versión nueva)", "base": (
            "Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_260412_rank_128_fp16.safetensors",
            "Wan_2_2_I2V_A14B_LOW_lightx2v_4step_lora_260412_rank_128_fp16.safetensors")},
    }
    for weight in (0.6, 0.8, 1.0):
        # A Wan 2.1 LoRA is one file: the same one goes to both models.
        variants[f"pelea_{weight}"] = {
            "label": f"Pelea (Wan 2.1), fuerza {weight}", "fight_only": True, "trigger": "dajia, ",
            "loras": [("wan2.1-fight.safetensors", "wan2.1-fight.safetensors", weight)]}
    # Lightning only in the second half: the plain model decides the movement,
    # Lightning draws the detail. "high_steps" is the plain model's full
    # schedule, of which it runs the first half.
    for steps in (12, 20):
        variants[f"mixto_{steps}"] = {
            "label": f"Mixto: movimiento sin Lightning ({steps // 2} pasos), detalle con Lightning",
            "high_steps": steps}
    # Last: by far the slowest.
    variants["sin_lightning"] = {"label": "Sin Lightning (20 pasos)", "base": None}
    return variants


def slug(text):
    return re.sub(r"[^a-z0-9_.-]+", "_", str(text).lower()).strip("_.") or "x"


def all_variants(config):
    variants = base_variants()
    slow = variants.pop("sin_lightning")
    for extra in config.get("extra_loras") or []:
        if not extra.get("high") and not extra.get("low"):
            raise SystemExit(f"extra_loras '{extra.get('name')}': falta 'high' o 'low'.")
        for weight in extra.get("weights") or [0.6, 0.8, 1.0]:
            variants[f"{slug(extra['name'])}_{weight}"] = {
                "label": f"{extra['name']}, fuerza {weight}",
                "fight_only": bool(extra.get("fight_only")),
                "trigger": extra.get("trigger", ""),
                "loras": [(extra.get("high"), extra.get("low"), float(weight))]}
    variants["sin_lightning"] = slow
    return variants


def pick_variants(spec, known):
    if not spec:
        return dict(known)
    chosen = {}
    for name in [n.strip() for n in spec.split(",") if n.strip()]:
        parts = name.split("+")
        for part in parts:
            if part not in known:
                raise SystemExit(f"No existe la variante '{part}'. Hay: {', '.join(known)}")
        made = {"label": " + ".join(known[p]["label"] for p in parts), "loras": [], "trigger": ""}
        for part in parts:
            source = known[part]
            if "base" in source:
                if "base" in made:
                    raise SystemExit(f"'{name}': solo una de sus partes puede reemplazar a Lightning.")
                made["base"] = source["base"]
            if source.get("high_steps"):
                if made.get("high_steps"):
                    raise SystemExit(f"'{name}': solo una de sus partes puede ser mixta.")
                made["high_steps"] = source["high_steps"]
            made["loras"] += source.get("loras", [])
            made["trigger"] += source.get("trigger", "")
            made["fight_only"] = made.get("fight_only", False) or source.get("fight_only", False)
        if made.get("high_steps") and made.get("base", True) is None:
            raise SystemExit(f"'{name}': 'mixto' y 'sin_lightning' no se combinan.")
        if len(made["loras"]) > 4:
            raise SystemExit(f"'{name}': caben 4 LoRAs adicionales como máximo.")
        chosen[name] = made
    return chosen


def files_of(variant):
    files = list(variant.get("base") or [])
    for high, low, _ in variant.get("loras", []):
        files += [f for f in (high, low) if f]
    return files


def fetch_loras(variants):
    """Downloads what is missing. Returns the variants that can run."""
    os.makedirs(LORA_DIR, exist_ok=True)
    ready = {}
    for name, variant in variants.items():
        try:
            for file in files_of(variant):
                path = os.path.join(LORA_DIR, file)
                if os.path.exists(path):
                    continue
                if file not in DOWNLOADS:
                    raise RuntimeError(f"falta el archivo {path}")
                print(f"Descargando {file}", flush=True)
                with urllib.request.urlopen(DOWNLOADS[file], timeout=60) as source, \
                        open(path + ".part", "wb") as target:
                    shutil.copyfileobj(source, target, 8 << 20)
                    size = int(source.headers.get("Content-Length") or 0)
                if size and os.path.getsize(path + ".part") != size:
                    raise RuntimeError(f"{file} se descargó incompleto")
                os.replace(path + ".part", path)
            ready[name] = variant
        except Exception as error:
            print(f"AVISO: se omite '{name}': {error}", flush=True)
    return ready


def load_handler():
    """handler.py's functions, without its last line, which starts the
    serverless loop (same as pod_server.py)."""
    with open(HANDLER_PATH, encoding="utf-8") as source:
        code = "".join(line for line in source
                       if not line.lstrip().startswith("runpod.serverless.start("))
    names = {"__name__": "handler", "__file__": HANDLER_PATH}
    exec(compile(code, HANDLER_PATH, "exec"), names)
    return names


def ensure_comfy():
    try:
        urllib.request.urlopen("http://127.0.0.1:8188/", timeout=5).close()
        return
    except Exception:
        pass
    if os.path.exists(COMFY_MAIN):
        print("Iniciando ComfyUI", flush=True)
        log = open("/tmp/lora_test_comfy.log", "ab")
        subprocess.Popen([sys.executable, COMFY_MAIN, "--listen", "127.0.0.1", "--port", "8188",
                          "--use-sage-attention"], stdout=log, stderr=log, start_new_session=True)


def build_prompt(workflow, scene, variant, image_name, frames, size, full_steps):
    p = workflow
    no_lightning = "base" in variant and variant["base"] is None
    mixed = variant.get("high_steps")
    steps = mixed or (full_steps if no_lightning else 4)
    p["244"]["inputs"]["image"] = image_name
    p["235"]["inputs"]["value"], p["236"]["inputs"]["value"] = size
    p["541"]["inputs"]["num_frames"] = frames
    p["498"]["inputs"]["context_frames"] = frames
    p["135"]["inputs"]["positive_prompt"] = variant.get("trigger", "") + scene["prompt"] + ACTION_MOTION
    p["135"]["inputs"]["negative_prompt"] = scene.get("negative_prompt") or NEGATIVE
    for sampler in ("220", "540"):
        p[sampler]["inputs"]["seed"] = int(scene.get("seed", 42))
    p["569"]["inputs"]["value"] = steps
    p["575"]["inputs"]["value"] = max(1, steps // 2)
    # Lightning is distilled for cfg 1 (2 on the first step only, as in
    # production); the plain model needs real guidance on every step.
    cfg = 3.5 if no_lightning or mixed else 2.0
    p["570"]["inputs"]["cfg_scale_start"] = p["570"]["inputs"]["cfg_scale_end"] = cfg
    if no_lightning or mixed:
        p["570"]["inputs"]["end_percent"] = 1.0
    if mixed:
        # Halfway through 4 steps is the same noise level as halfway through
        # the longer schedule, so Lightning picks up where the first pass ends.
        p["540"]["inputs"]["steps"], p["540"]["inputs"]["start_step"] = 4, 2
    p["540"]["inputs"]["cfg"] = 3.5 if no_lightning else 1.0

    for side, node in enumerate(("279", "553")):
        slots = p[node]["inputs"]
        if variant.get("base"):
            slots["lora_0"] = variant["base"][side]
        if no_lightning or (mixed and side == 0):
            slots["lora_0"] = "none"
        for i, lora in enumerate(variant.get("loras", []), start=1):
            if lora[side]:
                slots[f"lora_{i}"], slots[f"strength_{i}"] = lora[side], lora[2]
    if no_lightning and not variant.get("loras"):
        # No LoRA at all: the samplers read the models directly.
        for sampler, node in (("220", "556"), ("540", "552")):
            p[sampler]["inputs"]["model"] = p[node]["inputs"]["model"]
        for node in ("279", "553", "552", "556"):
            del p[node]
    if mixed and not any(lora[0] for lora in variant.get("loras", [])):
        p["220"]["inputs"]["model"] = p["556"]["inputs"]["model"]
        del p["279"], p["556"]
    return p


PAGE = """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Prueba de LoRAs</title><style>
body{font:16px system-ui;margin:0;background:#14161a;color:#eceef1}
header{position:sticky;top:0;z-index:1;background:#14161a;padding:12px 20px;border-bottom:1px solid #343941}
button{font:inherit;padding:6px 14px;margin:2px;border:1px solid #59616d;border-radius:6px;background:#262a31;color:inherit;cursor:pointer}
button[aria-pressed=true]{background:#eceef1;color:#14161a}
section{padding:12px 20px 28px}p{color:#aab1bb;max-width:90ch}
.row{display:grid;grid-template-columns:repeat(auto-fill,minmax(@@MIN@@px,1fr));gap:14px}
figure{margin:0}video{width:100%;display:block;background:#000;border-radius:6px}figcaption{padding:6px 0}
small{color:#aab1bb}</style>
<header><button id="play">Pausar / seguir</button><button id="again">Desde el inicio</button>
<button data-speed="1" aria-pressed="true">Normal</button><button data-speed="0.5">Lento</button>
<button data-speed="0.25">Muy lento</button><button id="back">◀ Cuadro</button><button id="next">Cuadro ▶</button></header>
@@BODY@@<script>
const v=[...document.querySelectorAll('video')];let on=true;
const each=f=>v.forEach(f);
// Every clip follows the clock of the first one of its row.
const rows=[...document.querySelectorAll('.row')].map(r=>[...r.querySelectorAll('video')]);
const play=()=>{on=true;each(x=>x.play().catch(()=>{}))},stop=()=>{on=false;each(x=>x.pause())};
setInterval(()=>{if(on)rows.forEach(([a,...o])=>o.forEach(x=>{if(Math.abs(x.currentTime-a.currentTime)>.08)x.currentTime=a.currentTime}))},700);
document.getElementById('play').onclick=()=>on?stop():play();
document.getElementById('again').onclick=()=>{each(x=>x.currentTime=0);play()};
const step=d=>{stop();rows.forEach(r=>{const t=Math.max(0,r[0].currentTime+d/@@FPS@@);r.forEach(x=>x.currentTime=t)})};
document.getElementById('back').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);
document.querySelectorAll('[data-speed]').forEach(b=>b.onclick=()=>{each(x=>x.playbackRate=+b.dataset.speed);
document.querySelectorAll('[data-speed]').forEach(o=>o.setAttribute('aria-pressed',o===b))});
</script></html>"""


def write_page(folder, scenes, variants, results, size, fps):
    body = []
    for scene in scenes:
        cards = []
        for name, variant in variants.items():
            result = results.get(f"{scene['id']}/{name}")
            if not result:
                continue
            label = html.escape(variant["label"])
            if result.get("error"):
                cards.append(f"<figure><figcaption>{label}<br><small>Falló: "
                             f"{html.escape(result['error'][:300])}</small></figcaption></figure>")
            else:
                cards.append(f'<figure><video src="{html.escape(result["file"])}" muted loop autoplay '
                             f'playsinline preload="auto"></video><figcaption>{label}<br>'
                             f'<small>{result["seconds"]} s de GPU</small></figcaption></figure>')
        if cards:
            body.append(f"<section><h2>{html.escape(scene['id'])}</h2><p>{html.escape(scene['prompt'])}</p>"
                        f'<div class="row">{"".join(cards)}</div></section>')
    page = PAGE.replace("@@MIN@@", "420" if size[0] > size[1] else "240") \
        .replace("@@FPS@@", str(fps)).replace("@@BODY@@", "".join(body))
    with open(os.path.join(folder, "index.html"), "w", encoding="utf-8") as target:
        target.write(page)


def load_scenes(path):
    with open(path, encoding="utf-8") as source:
        config = json.load(source)
    folder, seen = os.path.dirname(os.path.abspath(path)), set()
    if not config.get("scenes"):
        raise SystemExit("El archivo no tiene escenas.")
    for number, scene in enumerate(config["scenes"], start=1):
        scene["id"] = slug(scene.get("id") or f"escena_{number}")
        if scene["id"] in seen:
            raise SystemExit(f"Hay dos escenas con el id '{scene['id']}'.")
        seen.add(scene["id"])
        if not scene.get("prompt") or not scene.get("image"):
            raise SystemExit(f"'{scene['id']}' necesita 'image' y 'prompt'.")
        scene["image"] = os.path.join(folder, scene["image"])
        if not os.path.isfile(scene["image"]):
            raise SystemExit(f"No existe la imagen {scene['image']}")
    return config


def main():
    parser = argparse.ArgumentParser(description="Compara LoRAs de Wan 2.2 lado a lado.")
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--out", default="/workspace/lora_test")
    parser.add_argument("--variants", help="lista separada por comas; a+b combina")
    parser.add_argument("--frames", type=int, default=49, help="49 = 3 s (producción), 81 = 5 s")
    parser.add_argument("--full-steps", type=int, default=20, help="pasos sin Lightning")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.frames % 4 != 1:
        raise SystemExit("--frames debe ser 4n+1: 49, 65, 81...")

    config = load_scenes(args.scenes)
    scenes = config["scenes"]
    size = (int(config.get("width", 1280)), int(config.get("height", 720)))
    if any(side % 16 for side in size):
        raise SystemExit("width y height deben ser múltiplos de 16.")
    variants = pick_variants(args.variants, all_variants(config))
    # Variant by variant, so the models and LoRAs are loaded as few times as possible.
    todo = [(scene, name) for name, variant in variants.items() for scene in scenes
            if scene.get("fight") or not variant.get("fight_only")]
    print(f"{len(todo)} clips de {args.frames} cuadros, {size[0]}x{size[1]}:")
    for scene, name in todo:
        print(f"  {scene['id']} / {name}")
    if args.dry_run:
        return

    folder = os.path.join(args.out, f"{args.frames}_cuadros")
    os.makedirs(folder, exist_ok=True)
    state = os.path.join(folder, "resultados.json")
    results = {}
    if os.path.exists(state):
        with open(state, encoding="utf-8") as source:
            results = json.load(source)
    shown = all_variants(config)
    shown.update(variants)
    # Combined variants of earlier runs stay on the page.
    for key in results:
        name = key.split("/", 1)[1]
        if name not in shown:
            shown[name] = {"label": results[key].get("label", name)}

    runnable = fetch_loras(variants)
    ensure_comfy()
    worker = load_handler()
    worker["wait_for_comfy"]()
    fps, failed = 32, 0
    for number, (scene, name) in enumerate(todo, start=1):
        key = f"{scene['id']}/{name}"
        file = f"{scene['id']}__{slug(name.replace('+', '-con-'))}.mp4"
        if name not in runnable:
            continue
        if not results.get(key, {}).get("error") and key in results and \
                os.path.exists(os.path.join(folder, file)):
            print(f"[{number}/{len(todo)}] {key}: ya estaba hecho", flush=True)
            continue
        print(f"[{number}/{len(todo)}] {key}...", flush=True)
        started = time.time()
        try:
            prompt = build_prompt(worker["load_workflow"](WORKFLOW), scene, runnable[name],
                                  worker["comfy_name"](scene["image"]), args.frames, size, args.full_steps)
            # last_frame off: that step uploads a picture to S3.
            fps = worker["add_finishing"](prompt, {"last_frame": False})
            videos = worker["run_comfy"](prompt, upload=False)
            if videos.get("error"):
                raise RuntimeError(videos["error"])
            made = worker["first_video_path"](videos)
            if not made:
                raise RuntimeError("ComfyUI no entregó ningún video")
            shutil.move(made, os.path.join(folder, file))
            results[key] = {"file": file, "seconds": round(time.time() - started)}
            print(f"    listo en {results[key]['seconds']} s", flush=True)
        except Exception as error:
            failed += 1
            results[key] = {"error": f"{type(error).__name__}: {error}"}
            print(f"    FALLÓ: {error}", flush=True)
        results[key]["label"] = runnable[name]["label"]
        with open(state + ".part", "w", encoding="utf-8") as target:
            json.dump(results, target, ensure_ascii=False, indent=1)
        os.replace(state + ".part", state)
        write_page(folder, scenes, shown, results, size, fps)

    archive = shutil.make_archive(folder, "zip", folder)
    skipped = [n for n in variants if n not in runnable]
    print(f"\nTerminado. Fallaron {failed}. Página: {folder}/index.html  Para descargar: {archive}")
    if skipped:
        print(f"Variantes omitidas: {', '.join(skipped)}")
    if failed or skipped:
        sys.exit(1)


if __name__ == "__main__":
    main()
