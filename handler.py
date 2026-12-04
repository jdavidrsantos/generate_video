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
import binascii
import subprocess
import time
import boto3 # NUEVO: Importación para S3

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

server_address = os.getenv('SERVER_ADDRESS', '127.0.0.1')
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
    p = {"prompt": prompt, "client_id": client_id}
    data = json.dumps(p).encode('utf-8')
    req = urllib.request.Request(url, data=data)
    return json.loads(urllib.request.urlopen(req).read())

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

def get_videos(ws, prompt):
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
                if USE_S3:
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
# LIP-SYNC (InfiniteTalk on Wan 2.1 I2V 480P)
# A job that carries a voice line ("audio"/"audio_url") returns a talking
# video of the image's person, mouth in sync with the audio. Same contract
# as the public InfiniteTalk endpoint: image, audio, prompt, size.
# ==========================================
TALK_FPS = 25
TALK_WORKFLOW = "/new_InfiniteTalk_api.json"


def audio_seconds(path):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=30,
        )
        return float(out.stdout.strip())
    except Exception:
        try:
            import librosa
            return float(librosa.get_duration(path=path))
        except Exception as e:
            logger.warning(f"Could not read audio length: {e}")
            return 0.0


def talk_size(image_path, job_input):
    """Explicit width/height win; otherwise "480p"/"720p" sets the long side
    and the image's own aspect ratio is kept (multiples of 16)."""
    if "width" in job_input and "height" in job_input:
        return (to_nearest_multiple_of_16(job_input["width"]),
                to_nearest_multiple_of_16(job_input["height"]))
    long_side = 1280 if str(job_input.get("size", "480p")).lower() == "720p" else 832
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


def run_comfy(prompt):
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
        return get_videos(ws, prompt)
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


def add_finishing(prompt, job_input):
    """Adds colour match, last-frame PNG and interpolation after the VAE
    decode that feeds the video writer (node 131). Returns the output fps."""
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

    if flag(job_input, "interpolate") and has_node("RIFE VFI"):
        prompt["903"] = {
            "class_type": "RIFE VFI",
            "inputs": {
                "ckpt_name": RIFE_CKPT,
                "frames": frames,
                "clear_cache_after_n_frames": 10,
                "multiplier": 2,
                "fast_mode": True,
                "ensemble": True,
                "scale_factor": 1.0,
            },
        }
        frames = ["903", 0]
        fps = WAN_FPS * 2

    writer["images"] = frames
    writer["frame_rate"] = fps
    return fps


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
    # The audio embeds need frames for the whole line plus one motion window;
    # the video is trimmed back to the audio when it is written.
    max_frames = int(seconds * TALK_FPS) + 81 if seconds > 0 else 81
    width, height = talk_size(image_path, job_input)
    logger.info(f"Lip-sync: {seconds:.2f}s audio, {max_frames} frames, {width}x{height}")

    prompt = load_workflow(TALK_WORKFLOW)
    prompt["284"]["inputs"]["image"] = image_path
    prompt["125"]["inputs"]["audio"] = audio_path
    prompt["135"]["inputs"]["positive_prompt"] = job_input.get(
        "prompt", "A person talking naturally to the camera.")
    if job_input.get("negative_prompt"):
        prompt["135"]["inputs"]["negative_prompt"] = job_input["negative_prompt"]
    prompt["245"]["inputs"]["value"] = width
    prompt["246"]["inputs"]["value"] = height
    prompt["270"]["inputs"]["value"] = max_frames
    prompt["128"]["inputs"]["seed"] = job_input.get("seed", 42)
    prompt["128"]["inputs"]["steps"] = job_input.get("steps", 6)

    videos = run_comfy(prompt)
    if isinstance(videos, dict) and "error" in videos:
        return videos
    for node_id in videos:
        for video in videos[node_id] or []:
            if video.get("url"):
                # "result" matches the public endpoint; "video" matches this worker.
                return {"result": video["url"], "video": video}
    return {"error": "Lip-sync produced no video."}
# ==========================================


def handler(job):
    job_input = job.get("input", {})
    logger.info(f"Received job input: {job_input}")
    task_id = f"task_{uuid.uuid4()}"

    if any(job_input.get(k) for k in ("audio", "audio_url", "wav_url", "audio_base64")):
        return handle_talk(job_input, task_id)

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

    prompt["244"]["inputs"]["image"] = image_path
    prompt["541"]["inputs"]["num_frames"] = length
    prompt["135"]["inputs"]["positive_prompt"] = job_input["prompt"]
    prompt["135"]["inputs"]["negative_prompt"] = job_input.get("negative_prompt", "bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards")
    
    prompt["220"]["inputs"]["seed"] = job_input.get("seed", 42)
    prompt["540"]["inputs"]["seed"] = job_input.get("seed", 42)
    
    cfg_val = job_input.get("cfg", 2.0)
    if "540" in prompt:
        prompt["540"]["inputs"]["cfg"] = cfg_val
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
        prompt["617"]["inputs"]["image"] = end_image_path_local
    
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

    # Finishing needs ComfyUI up to know which custom nodes are installed.
    wait_for_comfy()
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