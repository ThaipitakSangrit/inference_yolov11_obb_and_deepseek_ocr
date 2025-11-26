import logging
from fastapi import FastAPI
from ultralytics import YOLO
from transformers import AutoTokenizer
import sys
import os
sys.path.append(os.path.abspath('./models/DeepSeek_OCR'))
from models.DeepSeek_OCR.modeling_deepseekocr import DeepseekOCRForCausalLM
import torch
import re
from PIL import Image
from io import BytesIO
import base64
from pydantic import BaseModel
import numpy as np
import time
from fastapi.responses import JSONResponse
import cv2
import tempfile
import gc; gc.collect()
import uvicorn

# Setup logging
logging.basicConfig(filename="ocr_api_error_log.log", level=logging.ERROR, 
                    format="%(asctime)s - %(levelname)s - %(message)s")

# Instantiate FastAPI
app = FastAPI()

# Load model YOLOv11
model = YOLO(r".\models\YOLOv11\best.pt")

# Load model DeepSeek-OCR 
local_path = r".\models\DeepSeek_OCR"

tokenizer = AutoTokenizer.from_pretrained(local_path, trust_remote_code=True)
model_deepseek = DeepseekOCRForCausalLM.from_pretrained(local_path, trust_remote_code=True, use_safetensors=True)
# model_deepseek = DeepseekOCRForCausalLM.from_pretrained(local_path, torch_dtype=torch.float16, trust_remote_code=True, use_safetensors=True)
model_deepseek = model_deepseek.eval().cuda().to(torch.bfloat16)

def guess_ext_from_base64(b64_data: str) -> str:
    """เดาประเภทไฟล์จากข้อมูล base64 (magic bytes)"""
    if b64_data.startswith("iVBORw0KGgo"):
        return "png"
    elif b64_data.startswith("/9j/"):
        return "jpg"
    elif b64_data.startswith("R0lGOD"):
        return "gif"
    elif b64_data.startswith("UklGR"):
        return "webp"
    elif b64_data.startswith("Qk"):
        return "bmp"
    else:
        return "png"  # fallback default

# decode base64 function
def decode_base64(image_base64: bytes = None) -> Image.Image:
    try:
        # 🔹 แปลง bytes → string
        if isinstance(image_base64, (bytes, bytearray)):
            image_base64 = image_base64.decode("utf-8", errors="ignore")
        
        # 🔹 ตรวจว่ามี header ไหม
        header_match = re.match(r"data:image/(?P<ext>\w+);base64,(?P<data>.+)", image_base64)
        if header_match:
            ext = header_match.group("ext").lower()
            b64_data = header_match.group("data")
        else:
            b64_data = image_base64
            ext = guess_ext_from_base64(b64_data)
        
        # 🔹 base64 decode & เปิดรูป
        image_data = base64.b64decode(b64_data, validate=True)
        image = Image.open(BytesIO(image_data))

        # 🔹 บังคับโหลดทั้งหมด (กัน PIL “lazy load” แล้ว error ตอนใช้ต่อ)
        image.load()
        
        return image, ext
    except Exception:
        raise ValueError("Invalid image format")
    
# pydantic class
class ImageRequest(BaseModel):
    image: bytes = None
    
# ฟังก์ชันช่วย: เรียงลำดับ 4 จุด (ซ้ายบน, ขวาบน, ขวาล่าง, ซ้ายล่าง)
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left

    return rect

# prediction api endpoint
@app.post('/predict')
async def predict(request: ImageRequest):  
    try:
        start_time = time.time()  # start timing
        
        # Decode image
        image_rgb, ext = decode_base64(request.image)
        image_rgb = image_rgb.convert("RGB")
        
        # w, h = image_rgb.size
        # image_rgb = image_rgb.resize((w*2, h*2), Image.NEAREST)
        
        # ✅ แปลงเป็น NumPy array เพื่อใช้กับ OpenCV
        image_np = np.array(image_rgb) 
        
        # Inference with YOLOv11 model
        with torch.no_grad():
            results = model.predict(image_rgb, batch=1)
            
        result = []
        for res in results:
            if res.obb is not None:
                # shape: (N, 8) คือ array ของ 8 จุด (x1, y1, x2, y2, x3, y3, x4, y4)
                polygons = res.obb.xyxyxyxy.cpu().numpy()
                del res
                
                # แปลงเป็นกล่องสี่เหลี่ยมตรง (4 จุด) -> (N, 4, 2)
                boxes = polygons.reshape(-1, 4, 2)
                
                # 🛡️ check object detection found?
                if len(boxes) == 0:
                    processing_time = time.time() - start_time
                    return JSONResponse(status_code=200, content={"result": "No objects detected.", "Processing Time (seconds)": processing_time})
                
                # จัดเรียงกล่องสี่เหลี่ยมตามจุดบนสุด
                boxes_sorted = sorted(boxes, key=lambda pts: np.min(pts[:, 1]))
                
                # วนลูปปกติแบบเดิม เพิ่มแค่ order_points เข้าไป
                for i, pts in enumerate(boxes_sorted):
                    # หาจุด 4 จุด ซ้ายบน, ขวาบน, ซ้ายล่าง, ขวาล่าง [มุมองภาพเอียง]
                    pts_src = order_points(np.float32(pts)) 

                    # ✅ คำนวณหาความยาวของด้านแต่ละด้าน ของสี่เหลี่ยม
                    width_top = np.linalg.norm(pts_src[0] - pts_src[1]) # ความยาว ซ้ายบนถึงขวาบน
                    width_bottom = np.linalg.norm(pts_src[2] - pts_src[3]) # ความยาว ซ้ายล่างถึงขวาล่าง
                    height_left = np.linalg.norm(pts_src[0] - pts_src[3]) # ความยาว ซ้ายบนถึงซ้ายล่าง
                    height_right = np.linalg.norm(pts_src[1] - pts_src[2]) # ความยาว ขวาบนถึงขวาล่าง

                    # ✅ หาความกว้างที่สุดและความสูงที่สุด เพื่อแก้ปัญหาขนาดของด้านแต่ลด้านไม่เท่ากัน
                    width = max(1, int(max(width_top, width_bottom)))
                    height = max(1, int(max(height_left, height_right)))

                    # ✅ กำหนดจุดปลายทาง (เป็นแนวตรง)
                    pts_dst = np.float32([
                        [0, 0],
                        [width - 1, 0],
                        [width - 1, height - 1],
                        [0, height - 1]
                    ])

                    # ✅ Perspective transform
                    M = cv2.getPerspectiveTransform(pts_src, pts_dst)
                    warped = cv2.warpPerspective(image_np, M, (width, height))

                    # ✅ แปลงกลับเป็น PIL Image
                    image_cropped = Image.fromarray(warped)
                    w, h = image_cropped.size
                    
                    # w, h = image_cropped.size
                    # scale = 1024 / max(w, h)
                    # new_w = int(w * scale)
                    # new_h = int(h * scale)
                    # image_cropped = image_cropped.resize((new_w, new_h), Image.NEAREST)
                    
                    # ขนาดเป้าหมาย
                    target_w, target_h = 1280, 960
                    padded_image = Image.new("RGB", (target_w, target_h), (0, 0, 0)) # สร้างพื้นหลังสีดำ
                    left = (target_w - w) // 2 # หาค่า x ที่จะคำนวณตำแหน่งให้อยู่กึ่งกลาง
                    top = (target_h - h) // 2 # หาค่า y ที่จะคำนวณตำแหน่งให้อยู่กึ่งกลาง

                    # วางรูปเดิมลงบนพื้นหลังสีดำ
                    padded_image.paste(image_cropped, (left, top))
                    
                    # ✅ สร้าง temp file ตามชนิดจริง (ext ที่ decode ได้)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp_file:
                        temp_path = tmp_file.name
                        padded_image.save(temp_path)
                    
                    # Inference with DeepSeek-OCR model
                    prompt = "<image>\nFree OCR. "
                    result_path = r"./results_temp"
                    content_text = model_deepseek.infer(tokenizer, prompt=prompt, image_file=temp_path, output_path=result_path, base_size = 1024, image_size = 640, crop_mode=True, save_results = False, test_compress = True)
                    
                    content_text = content_text.replace("<｜end▁of▁sentence｜>", "").strip()
                    
                    os.remove(temp_path)
                    
                    result.append({
                        "line" : i + 1,
                        "bbox": pts.reshape(-1).astype(int).tolist(),  # ใช้ 8 ค่า (4 จุด)
                        "ocr_result": content_text
                    })
                    
                    # clear resource
                    del image_cropped, warped, M, pts_dst, pts_src, content_text
                    gc.collect()
                    
        del image_rgb, ext, image_np, results
        gc.collect()
        torch.cuda.empty_cache()            

        # calculate processing time
        processing_time = time.time() - start_time
        
        pred = {
            "result": result,
            "Processing Time (seconds)": processing_time
        }
        return JSONResponse(status_code=200, content=pred)
    
    except Exception as e:
        logging.error("Unhandled Exception", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    print("Starting FastAPI server...")
    uvicorn.run(app, host="localhost", port=8888)