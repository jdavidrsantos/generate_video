import runpod
from runpod.serverless.utils import rp_upload
import os
import websocket
import base64
import json
import uuid
import logging
import urllib.request
import urllib.parse
import urllib.error
import shutil
import binascii
import subprocess
import time
import boto3 # NUEVO: Importación para S3

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

server_address = os.getenv('SERVER_ADDRESS', '127.0.0.1')
# ComfyUI only loads input files from inside its input folder (path-traversal
# protection), so every job keeps its downloads in a folder there.
COMFY_INPUT = os.getenv('COMFY_INPUT_DIR', '/ComfyUI/input')


def comfy_name(path):
    """The name LoadImage/LoadAudio accept for a local file: its path relative
    to ComfyUI's input folder (a file outside it is copied in first)."""
    path = os.path.abspath(path)
    root = os.path.abspath(COMFY_INPUT)
    if os.path.commonpath([root, path]) != root:
        os.makedirs(root, exist_ok=True)
        copy = os.path.join(root, f"ext_{uuid.uuid4().hex[:12]}_{os.path.basename(path)}")
        shutil.copyfile(path, copy)
        path = copy
    return os.path.relpath(path, root)
client_id = str(uuid.uuid4())

# ==========================================
# CONFIGURACIÓN DE ALMACENAMIENTO S3 CREARAPIDO
# ==========================================
USE_S3 = True 

S3_BUCKET = "crearapido"
S3_REGION = "us-east-1"
S3_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID", "")
S3_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
S3_PUBLIC_URL = "https://ai.crearapido.com"

def upload_to_s3(file_path, folder="videos", ext="mp4", content_type="video/mp4"):
    s3_client = boto3.client(
        's3',
        region_name=S3_REGION,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY
    )

    # Generamos un nombre único para el archivo
    file_name = f"{folder}/wan2_2_{uuid.uuid4().hex[:12]}.{ext}"
    logger.info(f"Subiendo a S3: {file_name}")

    # Subimos el archivo a S3
    s3_client.upload_file(
        file_path,
        S3_BUCKET,
        file_name,
        ExtraArgs={'ContentType': content_type}
    )
    
    # Retornamos la URL pública usando el dominio configurado
    url = f"{S3_PUBLIC_URL}/{file_name}"
    logger.info(f"Video subido exitosamente. URL: {url}")
    return url
# ==========================================

def to_nearest_multiple_of_16(value):
    try:
        numeric_value = float(value)
    except Exception:
        raise Exception(f"width/height 값이 숫자가 아닙니다: {value}")
    adjusted = int(round(numeric_value / 16.0) * 16)
    if adjusted < 16:
        adjusted = 16
    return adjusted

def process_input(input_data, temp_dir, output_filename, input_type):
    if input_type == "path":
        logger.info(f"📁 경로 입력 처리: {input_data}")
        return input_data
    elif input_type == "url":
        logger.info(f"🌐 URL 입력 처리: {input_data}")
        os.makedirs(temp_dir, exist_ok=True)
        file_path = os.path.abspath(os.path.join(temp_dir, output_filename))
        return download_file_from_url(input_data, file_path)
    elif input_type == "base64":
        logger.info(f"🔢 Base64 입력 처리")
        return save_base64_to_file(input_data, temp_dir, output_filename)
    else:
        raise Exception(f"지원하지 않는 입력 타입: {input_type}")
        
def download_file_from_url(url, output_path):
    try:
        result = subprocess.run([
            'wget', '-O', output_path, '--no-verbose', url
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info(f"✅ URL에서 파일을 성공적으로 다운로드했습니다: {url} -> {output_path}")
            return output_path
        else:
            logger.error(f"❌ wget 다운로드 실패: {result.stderr}")
            raise Exception(f"URL 다운로드 실패: {result.stderr}")
    except subprocess.TimeoutExpired:
        logger.error("❌ 다운로드 시간 초과")
        raise Exception("다운로드 시간 초과")
    except Exception as e:
        logger.error(f"❌ 다운로드 중 오류 발생: {e}")
        raise Exception(f"다운로드 중 오류 발생: {e}")

def save_base64_to_file(base64_data, temp_dir, output_filename):
    try:
        decoded_data = base64.b64decode(base64_data)
        os.makedirs(temp_dir, exist_ok=True)
        file_path = os.path.abspath(os.path.join(temp_dir, output_filename))
        with open(file_path, 'wb') as f:
            f.write(decoded_data)
        logger.info(f"✅ Base64 입력을 '{file_path}' 파일로 저장했습니다.")
        return file_path
    except (binascii.Error, ValueError) as e:
        logger.error(f"❌ Base64 디코딩 실패: {e}")
        raise Exception(f"Base64 디코딩 실패: {e}")
    
def queue_prompt(prompt):
    url = f"http://{server_address}:8188/prompt"
    logger.info(f"Queueing prompt to: {url}")
    complete_inputs(prompt)
    p = {"prompt": prompt, "client_id": client_id}
    data = json.dumps(p).encode('utf-8')
    req = urllib.request.Request(url, data=data)
    try:
        return json.loads(urllib.request.urlopen(req).read())
    except urllib.error.HTTPError as e:
        # ComfyUI explains a rejected graph in the body; surface it in the job error.
        detail = e.read().decode("utf-8", "replace")
        try:
            body = json.loads(detail)
            parts = [body.get("error", {}).get("message", "")]
            for node_id, info in (body.get("node_errors") or {}).items():
                for err in info.get("errors", []):
                    parts.append(f"node {node_id} ({info.get('class_type')}): "
                                 f"{err.get('message')} {err.get('details', '')}".strip())
            detail = " | ".join(p for p in parts if p)
        except Exception:
            pass
        logger.error(f"ComfyUI rejected the workflow: {detail}")
        raise Exception(f"ComfyUI rejected the workflow: {detail[:1500]}")


_input_cache = {}


def node_inputs(class_type):
    """The node's required inputs from ComfyUI (cached), or None if unknown."""
    if class_type not in _input_cache:
        try:
            url = f"http://{server_address}:8188/object_info/{urllib.parse.quote(class_type)}"
            with urllib.request.urlopen(url, timeout=10) as response:
                info = json.loads(response.read()).get(class_type) or {}
            _input_cache[class_type] = (info.get("input") or {}).get("required") or {}
        except Exception as e:
            logger.warning(f"Could not read inputs of '{class_type}': {e}")
            _input_cache[class_type] = None
    return _input_cache[class_type]


def complete_inputs(prompt):
    """Fills any required input a node gained upstream (custom nodes are
    installed from their latest code) with the node's own default, so a new
    option never rejects the whole workflow."""
    for node_id, node in prompt.items():
        required = node_inputs(node.get("class_type", ""))
        if not required:
            continue
        inputs = node.setdefault("inputs", {})
        for name, spec in required.items():
            if name in inputs or not isinstance(spec, list) or not spec:
                continue
            kind = spec[0]
            opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if "default" in opts:
                value = opts["default"]
            elif isinstance(kind, list) and kind:
                value = kind[0]
            elif kind == "COMBO" and opts.get("options"):
                value = opts["options"][0]
            else:
                continue  # A link input (IMAGE, LATENT...) cannot be guessed.
            inputs[name] = value
            logger.info(f"Node {node_id} ({node['class_type']}): '{name}' defaulted to {value!r}")

def get_image(filename, subfolder, folder_type):
    url = f"http://{server_address}:8188/view"
    logger.info(f"Getting image from: {url}")
    data = {"filename": filename, "subfolder": subfolder, "type": folder_type}
    url_values = urllib.parse.urlencode(data)
    with urllib.request.urlopen(f"{url}?{url_values}") as response:
        return response.read()

def get_history(prompt_id):
    url = f"http://{server_address}:8188/history/{prompt_id}"
    logger.info(f"Getting history from: {url}")
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read())

def get_videos(ws, prompt, upload=True):
    prompt_id = queue_prompt(prompt)['prompt_id']
    output_videos = {}
    while True:
        out = ws.recv()
        if isinstance(out, str):
            message = json.loads(out)
            # Capturar errores internos de ComfyUI
            if message['type'] == 'execution_error':
                error_data = message['data']
                logger.error(f"ComfyUI Execution Error: {error_data}")
                return {"error": f"ComfyUI Error: {error_data.get('exception_type')} - {error_data.get('exception_message')}"}

            if message['type'] == 'executing':
                data = message['data']
                if data['node'] is None and data['prompt_id'] == prompt_id:
                    break
        else:
            continue

    history = get_history(prompt_id)[prompt_id]
    for node_id in history['outputs']:
        node_output = history['outputs'][node_id]
        videos_output = []
        if 'gifs' in node_output:
            for video in node_output['gifs']:
                video_path = video['fullpath']
                logger.info(f"Video generado localmente en: {video_path}")
                if USE_S3 and upload:
                    try:
                        url = upload_to_s3(video_path)
                        videos_output.append({"url": url})
                    except Exception as e:
                        logger.error(f"❌ Error subiendo a S3: {e}")
                        videos_output.append({"error": str(e), "path": video_path})
                else:
                    videos_output.append({"path": video_path})
        # Still images (the lossless last frame) are uploaded as PNG.
        for image in node_output.get('images', []) or []:
            if image.get('type') != 'output':
                continue
            try:
                data = get_image(image['filename'], image.get('subfolder', ''), image['type'])
                local = os.path.join("/tmp", f"frame_{uuid.uuid4().hex[:12]}.png")
                with open(local, 'wb') as f:
                    f.write(data)
                url = upload_to_s3(local, "frames", "png", "image/png") if USE_S3 else None
                videos_output.append({"image_url": url} if url else {"image_path": local})
            except Exception as e:
                logger.error(f"❌ Error subiendo cuadro: {e}")

        output_videos[node_id] = videos_output

    return output_videos

def load_workflow(workflow_path):
    with open(workflow_path, 'r') as file:
        return json.load(file)

# ==========================================
# TALKING VIDEO (Wan 2.2 S2V: speech-to-video)
# A job that carries a voice line ("audio"/"audio_url") returns a video of
# the image's person speaking it: lips in sync, with natural head, face,
# hand and body motion directed by the prompt. Same contract as the public
# InfiniteTalk endpoint: image, audio, prompt, size.
# ==========================================
S2V_FPS = 16
S2V_CHUNK = 77  # frames per S2V window (the model needs at least 73)
# 4 steps (the Lightning minimum) leaves fast hands smeared; 8 keeps them sharp.
S2V_STEPS = 8
S2V_NEGATIVE = (
    "static, frozen, still picture, statue, mannequin, motionless, stiff body, "
    "blurred details, overexposed, low quality, worst quality, JPEG artifacts, "
    "deformed, disfigured, bad hands, extra fingers, fused fingers, bad face, "
    "different person, changed outfit, subtitles, text, watermark, many people "
    "in the background"
)


# Speech features S2V listens to. "english" is the encoder S2V was trained
# with (XLSR-53, pretrained on 53 languages, fine-tuned on English);
# "spanish" is the same XLSR-53 base fine-tuned on Spanish, for A/B tests
# on Spanish narration. Job input "audio_encoder" picks one.
S2V_AUDIO_ENCODERS = {
    "english": "wav2vec2_large_english_fp16.safetensors",
    "spanish": "wav2vec2_large_spanish_fp16.safetensors",
}


def s2v_audio_encoder(job_input):
    name = str(job_input.get("audio_encoder") or "english").strip().lower()
    file = S2V_AUDIO_ENCODERS.get(name, S2V_AUDIO_ENCODERS["english"])
    if not os.path.exists(os.path.join("/ComfyUI/models/audio_encoders", file)):
        return S2V_AUDIO_ENCODERS["english"]
    return file


def audio_seconds(path):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode == 0 and out.stdout.strip():
            return float(out.stdout.strip())
    except Exception:
        pass
    # Fallbacks with libraries ComfyUI itself ships (PyAV, torchaudio).
    try:
        import av
        with av.open(path) as container:
            if container.duration:
                return container.duration / 1_000_000
            stream = container.streams.audio[0]
            return float(stream.duration * stream.time_base)
    except Exception:
        pass
    try:
        import torchaudio
        info = torchaudio.info(path)
        return info.num_frames / info.sample_rate
    except Exception as e:
        logger.warning(f"Could not read audio length: {e}")
        return 0.0


def talk_size(image_path, job_input):
    """Explicit width/height win; otherwise "480p"/"720p" sets the long side
    and the image's own aspect ratio is kept (multiples of 16)."""
    if "width" in job_input and "height" in job_input:
        return (to_nearest_multiple_of_16(job_input["width"]),
                to_nearest_multiple_of_16(job_input["height"]))
    # "720p" renders 1024 on the long side: sharp on phones and inside the
    # memory a 14B model needs for 77-frame windows.
    long_side = 1024 if str(job_input.get("size", "480p")).lower() == "720p" else 832
    try:
        from PIL import Image
        with Image.open(image_path) as im:
            w, h = im.size
    except Exception:
        w, h = 9, 16
    if h >= w:
        return to_nearest_multiple_of_16(long_side * w / h), long_side
    return long_side, to_nearest_multiple_of_16(long_side * h / w)


def wait_for_comfy():
    http_url = f"http://{server_address}:8188/"
    for attempt in range(180):
        try:
            urllib.request.urlopen(http_url, timeout=5)
            return
        except Exception:
            if attempt == 179:
                raise Exception("ComfyUI is not reachable.")
            time.sleep(1)


def run_comfy(prompt, upload=True):
    ws_url = f"ws://{server_address}:8188/ws?clientId={client_id}"
    wait_for_comfy()
    ws = websocket.WebSocket()
    for attempt in range(36):
        try:
            ws.connect(ws_url)
            break
        except Exception:
            if attempt == 35:
                raise Exception("ComfyUI websocket timed out (3 min).")
            time.sleep(5)
    try:
        return get_videos(ws, prompt, upload)
    finally:
        ws.close()


# ==========================================
# FINISHING for Wan 2.2 clips (on by default, each step can be turned off):
#  - color_match: pulls every frame's colour back to the start image, so a
#    take chained over several clips does not drift in skin tone or light.
#  - interpolate: RIFE doubles 16 fps to 32 fps for smooth motion.
#  - last_frame: the final frame as a lossless PNG, to start the next clip
#    of a continuous take without MP4 compression loss.
# A step whose custom node is missing is skipped, never fails the job.
# ==========================================
WAN_FPS = 16
RIFE_CKPT = os.getenv("RIFE_CKPT", "rife49.pth")
_node_cache = {}


def has_node(class_type):
    if class_type in _node_cache:
        return _node_cache[class_type]
    try:
        url = f"http://{server_address}:8188/object_info/{urllib.parse.quote(class_type)}"
        with urllib.request.urlopen(url, timeout=10) as response:
            found = class_type in json.loads(response.read())
        _node_cache[class_type] = found
        if not found:
            logger.warning(f"Node '{class_type}' is not installed; skipping that step.")
        return found
    except Exception as e:
        logger.warning(f"Could not check node '{class_type}': {e}")
        return False


def flag(job_input, key, default=True):
    value = job_input.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(value)


def low_noise_cfg(job_input):
    """CFG of the low-noise pass (sampler 540). `cfg` only drives the
    high-noise pass, through its schedule (570), which applies it on the first
    step alone. The Lightning LoRAs are distilled for cfg 1: any value above 1
    runs the model twice per step, so the default 1 halves the low-noise time.
    Send "cfg_low": 2 for the old behaviour."""
    try:
        return float(job_input.get("cfg_low", 1.0))
    except (TypeError, ValueError):
        return 1.0


def mixed_steps(job_input):
    """"mixed_steps": 12 leaves Lightning out of the high-noise half, where the
    movement is decided, and keeps it in the low-noise half, which draws the
    detail. The number is the plain model's full schedule, of which it runs the
    first half. Compared on 5 action scenes (2026-12-24, 49 frames, L40S):
    blows land and nothing darkens, in 235 s a clip instead of 116; 20 costs
    343 s and twists bodies in hard falls. 0 (the default) is Lightning alone."""
    try:
        steps = int(job_input.get("mixed_steps") or 0)
    except (TypeError, ValueError):
        return 0
    return min(steps, 40) // 2 * 2 if steps >= 4 else 0


def apply_mixed_steps(prompt, job_input):
    """Call after the usual steps, cfg and LoRAs are set. Returns the steps used."""
    high_steps = mixed_steps(job_input)
    if not high_steps:
        return 0
    # The second pass keeps Lightning's own short schedule. Halfway through it
    # is the same noise level as halfway through the longer one.
    low = prompt["540"]["inputs"]
    low["steps"] = prompt["569"]["inputs"]["value"]
    low["start_step"] = prompt["575"]["inputs"]["value"]
    prompt["569"]["inputs"]["value"] = high_steps
    prompt["575"]["inputs"]["value"] = high_steps // 2
    # The plain model needs real guidance on every step, not on the first alone.
    schedule = prompt["570"]["inputs"]
    schedule["cfg_scale_start"] = schedule["cfg_scale_end"] = float(job_input.get("mixed_cfg", 3.5))
    schedule["end_percent"] = 1.0
    loras = prompt["279"]["inputs"]
    loras["lora_0"] = "none"
    if all(loras.get(f"lora_{i}", "none") == "none" for i in range(5)):
        prompt["220"]["inputs"]["model"] = prompt["556"]["inputs"]["model"]
        del prompt["279"], prompt["556"]
    return high_steps


# ==========================================
# 1080p UPSCALE (SeedVR2 3B, ComfyUI native nodes, per the official
# "Upscale Video (SeedVR2 3B)" blueprint): a one-step video restorer that
# adds real detail, run on the 16 fps frames before RIFE so it upscales
# half the frames. The video is split into temporal chunks sized to the
# free VRAM and crossfaded back; colours are matched to the input (LAB).
# job_input "upscale": the target shorter side in pixels (e.g. 1080), or
# true for 1080. Skipped when the nodes are missing.
# ==========================================
SEEDVR2_MODEL = os.getenv("SEEDVR2_MODEL", "seedvr2_3b_fp16.safetensors")
SEEDVR2_VAE = "seedvr2_ema_vae_fp16.safetensors"


def upscale_target(job_input):
    value = job_input.get("upscale")
    if value is True:
        return 1080
    try:
        target = int(value or 0)
    except (TypeError, ValueError):
        return 0
    return min(max(target, 0), 2160)


def add_upscale(prompt, frames, job_input):
    target = upscale_target(job_input)
    if not target or not has_node("SeedVR2Conditioning"):
        return frames
    vae_tiles = {"tile_size": 512, "overlap": 128, "temporal_size": 64, "temporal_overlap": 8}
    prompt.update({
        "910": {"class_type": "ResizeImageMaskNode", "inputs": {
            "input": frames, "resize_type": "scale shorter dimension",
            "resize_type.shorter_size": target, "scale_method": "lanczos"}},
        "911": {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["910", 0]}},
        "912": {"class_type": "VAELoader", "inputs": {"vae_name": SEEDVR2_VAE}},
        "913": {"class_type": "UNETLoader", "inputs": {"unet_name": SEEDVR2_MODEL, "weight_dtype": "default"}},
        "914": {"class_type": "VAEEncodeTiled", "inputs": {
            "pixels": ["911", 0], "vae": ["912", 0], **vae_tiles}},
        "915": {"class_type": "SeedVR2TemporalChunk", "inputs": {
            "latent": ["914", 0], "temporal_overlap": 2, "chunking_mode": "auto"}},
        "916": {"class_type": "SeedVR2Conditioning", "inputs": {
            "model": ["913", 0], "vae_conditioning": ["915", 0]}},
        "917": {"class_type": "KSampler", "inputs": {
            "model": ["913", 0], "positive": ["916", 0], "negative": ["916", 1],
            "latent_image": ["915", 0], "seed": int(job_input.get("seed", 42)),
            "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
            "denoise": 1.0}},
        "918": {"class_type": "SeedVR2TemporalMerge", "inputs": {
            "latents": ["917", 0], "temporal_overlap": ["915", 1]}},
        "919": {"class_type": "VAEDecodeTiled", "inputs": {
            "samples": ["918", 0], "vae": ["912", 0], **vae_tiles}},
        "920": {"class_type": "SeedVR2PostProcessing", "inputs": {
            "images": ["919", 0], "original_resized_images": ["910", 0],
            "color_correction_method": "lab"}},
    })
    return ["920", 0]


# ==========================================
# PHASED 1080p FINISHING. Upscaling a whole film in the same run that made
# it ran out of RAM (the video models, every decoded segment and the 1080p
# frames at once). So an upscaled job runs in phases:
#   1. the video is made as usual, but saved near-lossless at 16 fps;
#   2. ComfyUI unloads the video models and clears its cache;
#   3. the film is upscaled (and interpolated) in chunks of 5 s, each read
#      from the saved file with a little context before it, so no chunk
#      starts cold; RIFE gets the next chunk's first frame, so the joins
#      interpolate like the rest;
#   4. ffmpeg joins the chunks (stream copy) and adds the audio back.
# ==========================================
UPSCALE_CHUNK = 80      # frames per chunk (5 s at 16 fps)
UPSCALE_CONTEXT = 8     # frames upscaled before a chunk, then dropped
PHASE_CRF = 12          # near-lossless for files that are processed again


def phase_one_input(job_input):
    """Finishing for the first phase: colour match only."""
    return {**job_input, "upscale": 0, "interpolate": False, "last_frame": False}


def free_comfy():
    """Unloads every model and clears ComfyUI's cache (applied between runs)."""
    try:
        request = urllib.request.Request(
            f"http://{server_address}:8188/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(request, timeout=10).read()
    except Exception as e:
        logger.warning(f"Could not ask ComfyUI to free memory: {e}")
    time.sleep(8)


def count_frames(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path],
        capture_output=True, text=True, timeout=300)
    return int(out.stdout.strip().split(",")[0])


def first_video_path(videos):
    paths = [item["path"] for items in videos.values() for item in (items or []) if item.get("path")]
    with_audio = [p for p in paths if p.endswith("-audio.mp4")]
    return (with_audio or paths or [None])[0]


def upscale_chunk_prompt(path, start, count, total, job_input, interpolate):
    """One chunk: frames [start, start + count) of the 16 fps file, upscaled
    and (optionally) interpolated, written near-lossless."""
    context = min(UPSCALE_CONTEXT, start)
    tail = 1 if interpolate and start + count < total else 0
    p = {"1": {"class_type": "VHS_LoadVideoPath", "inputs": {
        "video": path, "force_rate": 0, "custom_width": 0, "custom_height": 0,
        "frame_load_cap": context + count + tail, "skip_first_frames": start - context,
        "select_every_nth": 1}}}
    frames = add_upscale(p, ["1", 0], job_input)
    if context:
        p["2"] = {"class_type": "ImageFromBatch", "inputs": {
            "image": frames, "batch_index": context, "length": 4096}}
        frames = ["2", 0]
    fps = WAN_FPS
    if interpolate and has_node("RIFE VFI"):
        p["3"] = {"class_type": "RIFE VFI", "inputs": {
            "ckpt_name": RIFE_CKPT, "frames": frames, "clear_cache_after_n_frames": 10,
            "multiplier": 2, "fast_mode": False, "ensemble": True, "scale_factor": 1.0,
            "dtype": "float32", "torch_compile": False, "batch_size": 1}}
        frames, fps = ["3", 0], WAN_FPS * 2
        if tail:
            # count + 1 frames in -> 2 * count + 1 out; the last one is the
            # next chunk's first frame.
            p["4"] = {"class_type": "ImageFromBatch", "inputs": {
                "image": frames, "batch_index": 0, "length": 2 * count}}
            frames = ["4", 0]
    p["5"] = {"class_type": "VHS_VideoCombine", "inputs": {
        "images": frames, "frame_rate": fps, "loop_count": 0, "filename_prefix": "upscaled",
        "format": "video/h264-mp4", "pix_fmt": "yuv420p", "crf": PHASE_CRF,
        "save_metadata": False, "trim_to_audio": False, "pingpong": False, "save_output": True}}
    return p, fps


def finish_upscaled(video_path, job_input, interpolate, with_audio=False):
    """Phases 2-4 for a saved 16 fps video. Returns (url, fps, frames) or an
    {"error"} dict."""
    total = count_frames(video_path)
    free_comfy()
    pieces, fps = [], WAN_FPS
    for start in range(0, total, UPSCALE_CHUNK):
        count = min(UPSCALE_CHUNK, total - start)
        prompt, fps = upscale_chunk_prompt(video_path, start, count, total, job_input, interpolate)
        videos = run_comfy(prompt, upload=False)
        if isinstance(videos, dict) and "error" in videos:
            return videos
        piece = first_video_path(videos)
        if not piece:
            return {"error": "An upscaled chunk produced no video."}
        pieces.append(piece)
        logger.info(f"Upscaled frames {start}-{start + count - 1} of {total}")
    work = f"/tmp/finish_{uuid.uuid4().hex[:12]}"
    os.makedirs(work, exist_ok=True)
    listing = os.path.join(work, "pieces.txt")
    with open(listing, "w") as f:
        f.writelines(f"file '{p}'\n" for p in pieces)
    final = os.path.join(work, "final.mp4")
    command = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", listing]
    if with_audio:
        command += ["-i", video_path, "-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    command += ["-c:v", "copy", "-movflags", "+faststart", final]
    result = subprocess.run(command, capture_output=True, text=True, timeout=900)
    if result.returncode != 0:
        return {"error": f"Joining the upscaled chunks failed: {result.stderr[-500:]}"}
    try:
        url = upload_to_s3(final)
    finally:
        for file in pieces + [video_path, listing, final]:
            try:
                os.remove(file)
            except OSError:
                pass
    return url, fps, total


def run_phased(prompt, writer_id, job_input, with_audio=False):
    """Runs phase 1 (prompt already set up without upscale/RIFE) and the
    chunked finishing. Returns (url, fps, frames) or an {"error"} dict."""
    prompt[writer_id]["inputs"]["crf"] = PHASE_CRF
    videos = run_comfy(prompt, upload=False)
    if isinstance(videos, dict) and "error" in videos:
        return videos
    path = first_video_path(videos)
    if not path:
        return {"error": "The video produced no file to upscale."}
    return finish_upscaled(path, job_input, flag(job_input, "interpolate"), with_audio)


def add_finishing(prompt, job_input):
    """Adds colour match, last-frame PNG, 1080p upscale and interpolation
    after the VAE decode that feeds the video writer (node 131). Returns the
    output fps."""
    writer = prompt["131"]["inputs"]
    frames = writer["images"]
    fps = WAN_FPS

    strength = job_input.get("color_match", 0.5)
    try:
        strength = float(strength) if not isinstance(strength, bool) else (0.5 if strength else 0.0)
    except (TypeError, ValueError):
        strength = 0.5
    if strength > 0 and has_node("ColorMatch"):
        prompt["900"] = {
            "class_type": "ColorMatch",
            "inputs": {
                "image_ref": ["171", 0],  # the resized start image
                "image_target": frames,
                "method": "mkl",
                "strength": min(strength, 1.0),
                "multithread": True,
            },
        }
        frames = ["900", 0]

    if flag(job_input, "last_frame") and has_node("ImageFromBatch"):
        prompt["901"] = {
            "class_type": "ImageFromBatch",
            "inputs": {"image": frames, "batch_index": -1, "length": 1},
        }
        prompt["902"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["901", 0], "filename_prefix": "wan_last_frame"},
        }

    frames = add_upscale(prompt, frames, job_input)

    if flag(job_input, "interpolate") and has_node("RIFE VFI"):
        prompt["903"] = {
            "class_type": "RIFE VFI",
            "inputs": {
                "ckpt_name": RIFE_CKPT,
                "frames": frames,
                "clear_cache_after_n_frames": 10,
                "multiplier": 2,
                "fast_mode": False,
                "ensemble": True,
                "scale_factor": 1.0,
                "dtype": "float32",
                "torch_compile": False,
                "batch_size": 1,
            },
        }
        frames = ["903", 0]
        fps = WAN_FPS * 2

    writer["images"] = frames
    writer["frame_rate"] = fps
    return fps


def build_s2v_prompt(image_path, audio_path, text, negative, width, height,
                     chunks, seed, steps, interpolate, upscale_input=None,
                     audio_encoder=S2V_AUDIO_ENCODERS["english"],
                     driver=None):
    """Wan 2.2 S2V graph (ComfyUI native nodes), following the official
    template: a first 77-frame window, then one Extend window per extra
    77 frames of speech; Lightning LoRA at S2V_STEPS steps, cfg 1.

    `driver` = {"path", "length", "denoise"} talks over an animated clip of
    the same picture: sampling starts from that clip instead of pure noise,
    so its body and camera motion stay and the voice moves the mouth. One
    window only."""
    p = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "wan2.2_s2v_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
            "strength_model": 1.0}},
        "3": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["2", 0], "shift": 8.0}},
        "4": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": text}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": negative}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "8": {"class_type": "LoadImage", "inputs": {"image": comfy_name(image_path)}},
        "9": {"class_type": "LoadAudio", "inputs": {"audio": comfy_name(audio_path)}},
        "10": {"class_type": "AudioEncoderLoader", "inputs": {
            "audio_encoder_name": audio_encoder}},
        "11": {"class_type": "AudioEncoderEncode", "inputs": {"audio_encoder": ["10", 0], "audio": ["9", 0]}},
        "12": {"class_type": "WanSoundImageToVideo", "inputs": {
            "positive": ["5", 0], "negative": ["6", 0], "vae": ["7", 0],
            "width": width, "height": height, "length": S2V_CHUNK, "batch_size": 1,
            "audio_encoder_output": ["11", 0], "ref_image": ["8", 0]}},
        "13": {"class_type": "KSampler", "inputs": {
            "model": ["3", 0], "positive": ["12", 0], "negative": ["12", 1],
            "latent_image": ["12", 2], "seed": seed, "steps": steps, "cfg": 1.0,
            "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0}},
    }
    if driver:
        p["40"] = {"class_type": "VHS_LoadVideoPath", "inputs": {
            "video": driver["path"], "force_rate": S2V_FPS, "custom_width": 0,
            "custom_height": 0, "frame_load_cap": driver["length"],
            "skip_first_frames": 0, "select_every_nth": 1}}
        p["41"] = {"class_type": "ImageScale", "inputs": {
            "image": ["40", 0], "upscale_method": "lanczos",
            "width": width, "height": height, "crop": "center"}}
        p["42"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["41", 0], "vae": ["7", 0]}}
        p["12"]["inputs"]["length"] = driver["length"]
        p["13"]["inputs"]["latent_image"] = ["42", 0]
        p["13"]["inputs"]["denoise"] = driver["denoise"]
        chunks = 1
    latent = ["13", 0]
    node = 100
    for _ in range(max(0, chunks - 1)):
        ext, sample, concat = str(node), str(node + 1), str(node + 2)
        p[ext] = {"class_type": "WanSoundImageToVideoExtend", "inputs": {
            "positive": ["5", 0], "negative": ["6", 0], "vae": ["7", 0],
            "length": S2V_CHUNK, "video_latent": latent,
            "audio_encoder_output": ["11", 0], "ref_image": ["8", 0]}}
        p[sample] = {"class_type": "KSampler", "inputs": {
            "model": ["3", 0], "positive": [ext, 0], "negative": [ext, 1],
            "latent_image": [ext, 2], "seed": seed, "steps": steps, "cfg": 1.0,
            "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0}}
        p[concat] = {"class_type": "LatentConcat", "inputs": {
            "samples1": latent, "samples2": [sample, 0], "dim": "t"}}
        latent = [concat, 0]
        node += 3
    # Template fix for the VAE over-baking the first frame: repeat the first
    # latent frame, decode, then drop the extra decoded frames.
    p["20"] = {"class_type": "LatentCut", "inputs": {"samples": latent, "dim": "t", "index": 0, "amount": 1}}
    p["21"] = {"class_type": "LatentConcat", "inputs": {"samples1": ["20", 0], "samples2": latent, "dim": "t"}}
    p["22"] = {"class_type": "VAEDecode", "inputs": {"samples": ["21", 0], "vae": ["7", 0]}}
    p["23"] = {"class_type": "ImageFromBatch", "inputs": {"image": ["22", 0], "batch_index": 3, "length": 4096}}
    frames, fps = ["23", 0], S2V_FPS
    # Full HD: the talking clip gets the same 1080p upscale as the others,
    # so lips, teeth and eyes are as sharp as the rest of the film.
    if upscale_input:
        frames = add_upscale(p, frames, upscale_input)
    if interpolate and has_node("RIFE VFI"):
        p["24"] = {"class_type": "RIFE VFI", "inputs": {
            "ckpt_name": RIFE_CKPT, "frames": frames, "clear_cache_after_n_frames": 10,
            "multiplier": 2, "fast_mode": False, "ensemble": True, "scale_factor": 1.0,
            "dtype": "float32", "torch_compile": False, "batch_size": 1}}
        frames, fps = ["24", 0], S2V_FPS * 2
    # The voice line is muxed in and the video is cut to its length.
    p["30"] = {"class_type": "VHS_VideoCombine", "inputs": {
        "images": frames, "audio": ["9", 0], "frame_rate": fps, "loop_count": 0,
        "filename_prefix": "WanS2V", "format": "video/h264-mp4", "pix_fmt": "yuv420p",
        "crf": 19, "save_metadata": False, "trim_to_audio": True, "pingpong": False,
        "save_output": True}}
    return p, fps


# How much of the animated clip is redrawn to make it talk: low keeps the clip
# and barely opens the mouth, 1 ignores it (the old picture-only result).
TALK_DENOISE = float(os.getenv("TALK_DENOISE", "0.8"))


def talk_window_length(seconds):
    """Frames (4k + 1) of a single window that cover `seconds`. The decode
    below yields 4T - 2 frames for T latents (see the template fix)."""
    wanted = max(1, int(-(-seconds * S2V_FPS // 1)))
    latents = -(-(wanted + 2) // 4)
    return max(S2V_CHUNK, (latents - 1) * 4 + 1)


def talk_driver(job_input, task_id, seconds):
    """The animated clip a talking job starts from, or None to speak from
    the picture alone: no clip sent, unreadable, or shorter than the line."""
    url = job_input.get("video") or job_input.get("video_url")
    if not url or seconds <= 0:
        return None
    try:
        path = process_input(url, task_id, "talk_driver.mp4", "url")
        length = talk_window_length(seconds)
        available = round(audio_seconds(path) * S2V_FPS)
        if available < length:
            logger.warning(f"Driver clip has {available} frames, the line needs {length}; "
                           "talking from the picture.")
            return None
        denoise = float(job_input.get("denoise", TALK_DENOISE))
        return {"path": path, "length": length, "denoise": min(1.0, max(0.05, denoise))}
    except Exception as error:
        logger.warning(f"Driver clip not usable ({error}); talking from the picture.")
        return None


def handle_talk(job_input, task_id):
    image_url = job_input.get("image") or job_input.get("image_url")
    audio_url = job_input.get("audio") or job_input.get("audio_url") or job_input.get("wav_url")
    if image_url:
        image_path = process_input(image_url, task_id, "talk_image.png", "url")
    elif job_input.get("image_base64"):
        image_path = process_input(job_input["image_base64"], task_id, "talk_image.png", "base64")
    else:
        return {"error": "Lip-sync needs an image."}
    if audio_url:
        ext = os.path.splitext(urllib.parse.urlparse(audio_url).path)[1] or ".mp3"
        audio_path = process_input(audio_url, task_id, f"talk_audio{ext}", "url")
    elif job_input.get("audio_base64"):
        audio_path = process_input(job_input["audio_base64"], task_id, "talk_audio.mp3", "base64")
    else:
        return {"error": "Lip-sync needs an audio line."}

    seconds = audio_seconds(audio_path)
    # One 77-frame window per ~4.8 s of speech; the video is cut to the audio.
    needed = int(seconds * S2V_FPS) + 4 if seconds > 0 else S2V_CHUNK
    chunks = max(1, min(int(job_input.get("max_chunks", 4)), -(-needed // S2V_CHUNK)))
    width, height = talk_size(image_path, job_input)
    text = job_input.get("prompt") or (
        "The person speaks directly to the camera with natural, expressive lip "
        "movement, lively facial expressions, small head nods and natural hand gestures.")
    wait_for_comfy()
    driver = talk_driver(job_input, task_id, seconds)
    if upscale_target(job_input):
        prompt, _ = build_s2v_prompt(
            image_path, audio_path, text, job_input.get("negative_prompt") or S2V_NEGATIVE,
            width, height, chunks, int(job_input.get("seed", 42)),
            int(job_input.get("steps", S2V_STEPS)), False, None, s2v_audio_encoder(job_input), driver)
        logger.info(f"S2V talk: {seconds:.2f}s audio, {chunks} window(s), phased 1080p")
        done = run_phased(prompt, "30", job_input, with_audio=True)
        if isinstance(done, dict):
            return done
        url, fps, _ = done
        return {"result": url, "video": {"url": url}, "fps": fps, "over_video": bool(driver)}
    prompt, fps = build_s2v_prompt(
        image_path, audio_path, text, job_input.get("negative_prompt") or S2V_NEGATIVE,
        width, height, chunks, int(job_input.get("seed", 42)),
        int(job_input.get("steps", S2V_STEPS)), flag(job_input, "interpolate"),
        job_input, s2v_audio_encoder(job_input), driver)
    logger.info(f"S2V talk: {seconds:.2f}s audio, {chunks} window(s), {width}x{height}, {fps} fps, "
                f"driver {driver}")

    videos = run_comfy(prompt)
    if isinstance(videos, dict) and "error" in videos:
        return videos
    for node_id in videos:
        for video in videos[node_id] or []:
            if video.get("url"):
                # "result" matches the public endpoint; "video" matches this worker.
                return {"result": video["url"], "video": video, "fps": fps,
                        "over_video": bool(driver)}
    return {"error": "Lip-sync produced no video."}
# ==========================================


# ==========================================
# ONE-TAKE FILM (Stable Video Infinity 2.0 Pro)
# A whole uninterrupted shot rendered in ONE job: segment after segment of
# 81 frames, each continuing the previous one's motion. Every segment is
# conditioned on the anchor (the approved first frame, so the character
# never drifts) plus the last latent of the segment before it (so motion
# and camera carry on without a seam). Each later segment re-renders the
# anchor frame and that motion latent first: those 5 frames are dropped.
# Input: "svi": true, "image_url" (the first frame), "segments": [{"prompt"}]
# (one per 5 s; "segment_frames" 81-121, default 81), plus the usual size, steps, cfg, seed, LoRAs and finishing
# (color_match, upscale, interpolate).
# ==========================================
SVI_FRAMES = 81
SVI_OVERLAP = 5  # anchor frame + one motion latent (4 frames)
SVI_MAX_SEGMENTS = int(os.getenv("SVI_MAX_SEGMENTS", "12"))
SVI_LORA_HIGH = "SVI_v2_PRO_Wan2.2-I2V-A14B_HIGH_lora_rank_128_fp16.safetensors"
SVI_LORA_LOW = "SVI_v2_PRO_Wan2.2-I2V-A14B_LOW_lora_rank_128_fp16.safetensors"
SVI_LORA_SLOT = 4  # the last LoRA slot; extra lora_pairs use slots 1-3
SVI_COLOR_MATCH = float(os.getenv("SVI_COLOR_MATCH", "0.7"))
# Lab mean/std transfer on the GPU (KJNodes ColorMatchV2). The CPU "mkl"
# method took about 11 minutes for a 30-second take on the worker's few CPUs.
SVI_COLOR_METHOD = os.getenv("SVI_COLOR_METHOD", "reinhard_lab_gpu")


def svi_color_match(job_input):
    """How strongly each segment's colors are pulled back to the take's first
    frame (0 = off). Long takes slowly drift (a blue or purple cast, skin and
    eye colors shifting); matching every segment to the anchor stops it. Below
    1, so light that really changes (walking toward a window) still shows."""
    try:
        return min(max(float(job_input.get("color_match", SVI_COLOR_MATCH)), 0.0), 1.0)
    except (TypeError, ValueError):
        return SVI_COLOR_MATCH


def build_svi_prompt(base, segments, negative, seed, svi_strength, seg_frames=SVI_FRAMES,
                     color_match=0.0):
    """Turns the single-clip workflow into a chained SVI graph. Keeps the
    loaders, LoRAs, start-image resize (171) and writer (131) of `base`.
    With color_match > 0 every decoded segment is color-matched (Lab, GPU) to the
    resized first frame before the segments are joined."""
    p = {k: v for k, v in base.items() if k not in (
        "130", "135", "173", "193", "220", "498", "540", "541", "612")}
    p["279"]["inputs"][f"lora_{SVI_LORA_SLOT}"] = SVI_LORA_HIGH
    p["279"]["inputs"][f"strength_{SVI_LORA_SLOT}"] = svi_strength
    p["553"]["inputs"][f"lora_{SVI_LORA_SLOT}"] = SVI_LORA_LOW
    p["553"]["inputs"][f"strength_{SVI_LORA_SLOT}"] = svi_strength
    # The anchor: the resized first frame, VAE-encoded once.
    p["700"] = {"class_type": "WanVideoEncode", "inputs": {
        "vae": ["129", 0], "image": ["171", 0], "enable_vae_tiling": False,
        "tile_x": 272, "tile_y": 272, "tile_stride_x": 144, "tile_stride_y": 128}}
    high, low, decode = base["220"]["inputs"], base["540"]["inputs"], base["612"]["inputs"]
    prev, frames = None, None
    for i, segment in enumerate(segments):
        n = 1000 + i * 10
        text, embeds, hi, lo, dec, cut, join, match = (str(n + k) for k in range(8))
        p[text] = {"class_type": "WanVideoTextEncode", "inputs": {
            "positive_prompt": segment, "negative_prompt": negative,
            "force_offload": True, "use_disk_cache": False, "device": "gpu",
            "t5": ["136", 0]}}
        embed_inputs = {"anchor_samples": ["700", 0], "num_frames": seg_frames,
                        "motion_latent_count": 1}
        if prev:
            embed_inputs["prev_samples"] = prev
        p[embeds] = {"class_type": "WanVideoSVIProEmbeds", "inputs": embed_inputs}
        hi_inputs = {k: v for k, v in high.items() if k != "context_options"}
        hi_inputs.update({"image_embeds": [embeds, 0], "text_embeds": [text, 0], "seed": seed + i})
        p[hi] = {"class_type": "WanVideoSampler", "inputs": hi_inputs}
        lo_inputs = {k: v for k, v in low.items() if k != "context_options"}
        lo_inputs.update({"image_embeds": [embeds, 0], "text_embeds": [text, 0],
                          "samples": [hi, 0], "seed": seed + i})
        p[lo] = {"class_type": "WanVideoSampler", "inputs": lo_inputs}
        prev = [lo, 0]
        p[dec] = {"class_type": "WanVideoDecode", "inputs": {**decode, "samples": [lo, 0]}}
        images = [dec, 0]
        if color_match > 0:
            p[match] = {"class_type": "ColorMatchV2", "inputs": {
                "image_target": [dec, 0], "image_ref": ["171", 0], "method": SVI_COLOR_METHOD,
                "strength": color_match, "multithread": True}}
            images = [match, 0]
        if frames is None:
            frames = images
            continue
        p[cut] = {"class_type": "ImageFromBatch", "inputs": {
            "image": images, "batch_index": SVI_OVERLAP, "length": 4096}}
        p[join] = {"class_type": "ImageBatch", "inputs": {"image1": frames, "image2": [cut, 0]}}
        frames = [join, 0]
    p["131"]["inputs"]["images"] = frames
    return p


def svi_frame_count(segments, seg_frames=SVI_FRAMES):
    return seg_frames + (seg_frames - SVI_OVERLAP) * max(0, segments - 1)


def svi_segment_frames(job_input):
    """Frames per segment: 4n+1 between 81 (what SVI was trained on) and 121."""
    try:
        n = int(job_input.get("segment_frames", SVI_FRAMES))
    except (TypeError, ValueError):
        n = SVI_FRAMES
    n = min(max(n, SVI_FRAMES), 121)
    return n - (n - 1) % 4


def handle_svi(job_input, task_id):
    raw = job_input.get("segments") or []
    segments = [str((s.get("prompt") if isinstance(s, dict) else s) or "").strip() for s in raw]
    segments = [s for s in segments if s][:SVI_MAX_SEGMENTS]
    if not segments:
        return {"error": "A one-take film needs at least one segment prompt."}
    # The film is one video: no last-frame PNG unless asked for.
    job_input = {"last_frame": False, **job_input}
    image_url = job_input.get("image_url") or job_input.get("image")
    if image_url:
        image_path = process_input(image_url, task_id, "svi_anchor.png", "url")
    elif job_input.get("image_base64"):
        image_path = process_input(job_input["image_base64"], task_id, "svi_anchor.png", "base64")
    else:
        return {"error": "A one-take film needs its first frame."}

    base = load_workflow("/new_Wan22_api.json")
    steps = int(job_input.get("steps", 10))
    cfg = job_input.get("cfg", 2.0)
    base["244"]["inputs"]["image"] = comfy_name(image_path)
    base["235"]["inputs"]["value"] = to_nearest_multiple_of_16(job_input.get("width", 480))
    base["236"]["inputs"]["value"] = to_nearest_multiple_of_16(job_input.get("height", 832))
    base["569"]["inputs"]["value"] = steps
    base["575"]["inputs"]["value"] = max(1, int(steps * 0.5))
    base["570"]["inputs"]["cfg_scale_start"] = cfg
    base["570"]["inputs"]["cfg_scale_end"] = cfg
    base["540"]["inputs"]["cfg"] = low_noise_cfg(job_input)
    for i, pair in enumerate((job_input.get("lora_pairs") or [])[:SVI_LORA_SLOT - 1]):
        if pair.get("high"):
            base["279"]["inputs"][f"lora_{i + 1}"] = pair["high"]
            base["279"]["inputs"][f"strength_{i + 1}"] = pair.get("high_weight", 1.0)
        if pair.get("low"):
            base["553"]["inputs"][f"lora_{i + 1}"] = pair["low"]
            base["553"]["inputs"][f"strength_{i + 1}"] = pair.get("low_weight", 1.0)
    if job_input.get("lightning_high_weight") is not None:
        base["279"]["inputs"]["strength_0"] = float(job_input["lightning_high_weight"])

    seg_frames = svi_segment_frames(job_input)
    negative = job_input.get("negative_prompt") or base["135"]["inputs"]["negative_prompt"]
    prompt = build_svi_prompt(base, segments, negative, int(job_input.get("seed", 42)),
                              float(job_input.get("svi_strength", 1.0)), seg_frames,
                              svi_color_match(job_input))
    wait_for_comfy()
    frames = svi_frame_count(len(segments), seg_frames)
    if upscale_target(job_input):
        add_finishing(prompt, phase_one_input(job_input))
        logger.info(f"SVI one-take: {len(segments)} segment(s), {frames} frames, phased 1080p")
        done = run_phased(prompt, "131", job_input)
        if isinstance(done, dict):
            return done
        url, fps, frames = done
        return {"video": {"url": url}, "fps": fps, "frames": frames,
                "seconds": round(frames / WAN_FPS, 3), "segments": len(segments)}
    fps = add_finishing(prompt, job_input)
    logger.info(f"SVI one-take: {len(segments)} segment(s), {frames} frames at 16 fps, output {fps} fps, "
                f"upscale {upscale_target(job_input) or 'off'}")

    videos = run_comfy(prompt)
    if isinstance(videos, dict) and "error" in videos:
        return videos
    for node_id in videos:
        for item in videos[node_id] or []:
            if item.get("url"):
                return {"video": item, "fps": fps, "frames": frames,
                        "seconds": round(frames / WAN_FPS, 3), "segments": len(segments)}
    return {"error": "The one-take film produced no video."}


COMFY_LOST = ("Connection to remote host was lost", "ComfyUI is not reachable",
              "ComfyUI websocket timed out", "Connection refused")


def comfy_lost(error):
    text = f"{type(error).__name__}: {error}"
    return isinstance(error, websocket.WebSocketConnectionClosedException) or \
        any(mark in text for mark in COMFY_LOST)


def handler(job):
    # Downloads live in ComfyUI's input folder for the job and are removed after.
    task_dir = os.path.join(COMFY_INPUT, f"task_{uuid.uuid4()}")
    try:
        return run_job(job, task_dir)
    except Exception as error:
        if not comfy_lost(error):
            raise
        # ComfyUI died under this job (e.g. out of memory). The worker stays
        # up without it and would fail every job it is given after this one
        # (2026-12-12: a one-take crash, then every fallback clip failed with
        # "ComfyUI is not reachable"). Fail this job and have RunPod replace
        # the worker.
        logger.error(f"ComfyUI was lost ({error}); refreshing the worker.")
        return {"error": f"ComfyUI was lost: {error}", "refresh_worker": True}
    finally:
        shutil.rmtree(task_dir, ignore_errors=True)


def run_job(job, task_id):
    job_input = job.get("input", {})
    logger.info(f"Received job input: {job_input}")

    if any(job_input.get(k) for k in ("audio", "audio_url", "wav_url", "audio_base64")):
        return handle_talk(job_input, task_id)
    if flag(job_input, "svi", False):
        return handle_svi(job_input, task_id)

    image_path = None
    if "image_path" in job_input:
        image_path = process_input(job_input["image_path"], task_id, "input_image.jpg", "path")
    elif "image_url" in job_input:
        image_path = process_input(job_input["image_url"], task_id, "input_image.jpg", "url")
    elif "image_base64" in job_input:
        image_path = process_input(job_input["image_base64"], task_id, "input_image.jpg", "base64")
    else:
        image_path = "/example_image.png"
        logger.info("기본 이미지 파일을 사용합니다: /example_image.png")

    end_image_path_local = None
    if "end_image_path" in job_input:
        end_image_path_local = process_input(job_input["end_image_path"], task_id, "end_image.jpg", "path")
    elif "end_image_url" in job_input:
        end_image_path_local = process_input(job_input["end_image_url"], task_id, "end_image.jpg", "url")
    elif "end_image_base64" in job_input:
        end_image_path_local = process_input(job_input["end_image_base64"], task_id, "end_image.jpg", "base64")
    
    lora_pairs = job_input.get("lora_pairs", [])
    lora_count = min(len(lora_pairs), 4)
    if lora_count > len(lora_pairs):
        logger.warning(f"LoRA 개수가 {len(lora_pairs)}개입니다. 최대 4개까지만 지원됩니다. 처음 4개만 사용합니다.")
        lora_pairs = lora_pairs[:4]
    
    workflow_file = "/new_Wan22_flf2v_api.json" if end_image_path_local else "/new_Wan22_api.json"
    logger.info(f"Using {'FLF2V' if end_image_path_local else 'single'} workflow with {lora_count} LoRA pairs")
    
    prompt = load_workflow(workflow_file)
    
    length = job_input.get("length", 81)
    steps = job_input.get("steps", 10)

    prompt["244"]["inputs"]["image"] = comfy_name(image_path)
    prompt["541"]["inputs"]["num_frames"] = length
    prompt["135"]["inputs"]["positive_prompt"] = job_input["prompt"]
    prompt["135"]["inputs"]["negative_prompt"] = job_input.get("negative_prompt", "bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards")
    
    prompt["220"]["inputs"]["seed"] = job_input.get("seed", 42)
    prompt["540"]["inputs"]["seed"] = job_input.get("seed", 42)
    
    cfg_val = job_input.get("cfg", 2.0)
    if "540" in prompt:
        prompt["540"]["inputs"]["cfg"] = low_noise_cfg(job_input)
    if "570" in prompt:
        prompt["570"]["inputs"]["cfg_scale_start"] = cfg_val
        prompt["570"]["inputs"]["cfg_scale_end"] = cfg_val
    
    original_width = job_input.get("width", 480)
    original_height = job_input.get("height", 832)
    adjusted_width = to_nearest_multiple_of_16(original_width)
    adjusted_height = to_nearest_multiple_of_16(original_height)
    if adjusted_width != original_width:
        logger.info(f"Width adjusted to nearest multiple of 16: {original_width} -> {adjusted_width}")
    if adjusted_height != original_height:
        logger.info(f"Height adjusted to nearest multiple of 16: {original_height} -> {adjusted_height}")
    prompt["235"]["inputs"]["value"] = adjusted_width
    prompt["236"]["inputs"]["value"] = adjusted_height
    prompt["498"]["inputs"]["context_overlap"] = job_input.get("context_overlap", 48)
    prompt["498"]["inputs"]["context_frames"] = length

    if "569" in prompt:
        prompt["569"]["inputs"]["value"] = steps
        logger.info(f"Total Steps set to: {steps}")
    if "575" in prompt:
        split_step = max(1, int(steps * 0.5))
        prompt["575"]["inputs"]["value"] = split_step
        logger.info(f"Split Step set to: {split_step}")

    if end_image_path_local:
        prompt["617"]["inputs"]["image"] = comfy_name(end_image_path_local)
    
    if lora_count > 0:
        high_lora_node_id = "279"
        low_lora_node_id = "553"
        for i, lora_pair in enumerate(lora_pairs):
            if i < 4: 
                lora_high = lora_pair.get("high")
                lora_low = lora_pair.get("low")
                lora_high_weight = lora_pair.get("high_weight", 1.0)
                lora_low_weight = lora_pair.get("low_weight", 1.0)
                if lora_high:
                    prompt[high_lora_node_id]["inputs"][f"lora_{i+1}"] = lora_high
                    prompt[high_lora_node_id]["inputs"][f"strength_{i+1}"] = lora_high_weight
                if lora_low:
                    prompt[low_lora_node_id]["inputs"][f"lora_{i+1}"] = lora_low
                    prompt[low_lora_node_id]["inputs"][f"strength_{i+1}"] = lora_low_weight

    mixed = apply_mixed_steps(prompt, job_input)
    if mixed:
        logger.info(f"Mixed: {mixed // 2} high-noise steps without Lightning, then Lightning")

    # Finishing needs ComfyUI up to know which custom nodes are installed.
    wait_for_comfy()
    if upscale_target(job_input):
        add_finishing(prompt, phase_one_input(job_input))
        done = run_phased(prompt, "131", job_input)
        if isinstance(done, dict):
            return done
        url, fps, _ = done
        return {"video": {"url": url}, "fps": fps}
    fps = add_finishing(prompt, job_input)
    logger.info(f"Finishing: output at {fps} fps, nodes {[k for k in ('900', '902', '903') if k in prompt]}")

    videos = run_comfy(prompt)

    # Retornar el resultado directamente si existe
    if isinstance(videos, dict) and "error" in videos:
        return videos

    video = None
    last_frame = None
    for node_id in videos:
        for item in videos[node_id] or []:
            if video is None and ("url" in item or "path" in item or "error" in item):
                video = item
            if last_frame is None and item.get("image_url"):
                last_frame = item["image_url"]
    if video is None:
        return {"error": "비디오를를 찾을 수 없습니다."}
    # "video" stays the first key: older clients take the first URL found.
    result = {"video": video, "fps": fps}
    if last_frame:
        result["last_frame"] = last_frame
    return result

runpod.serverless.start({"handler": handler})