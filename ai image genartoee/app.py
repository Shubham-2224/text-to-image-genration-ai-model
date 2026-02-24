from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

import torch
from PIL import Image
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
import io
import base64

app = Flask(__name__)
CORS(app)

# --- Configuration ---
MODEL_ID = os.getenv("MODEL_ID", "Lykon/dreamshaper-8")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", r"C:\Users\SHUBHAM\OneDrive\Desktop\ai image genrator\output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

QUALITY_TAGS = "masterpiece, best quality, highly detailed, sharp focus, 8k, ultra-detailed, professional photography"
NEGATIVE_PROMPT = "lowres, bad quality, blurry, distorted, deformed, watermark, signature, text, bad anatomy, out of focus, grainy, cartoon, drawing, sketch, poor rendering, low resolution, bad proportions, mutation, missing limbs"

# --- AI Engine Lazy Loading ---
pipe_t2i = None
pipe_i2i = None

def get_pipes():
    global pipe_t2i, pipe_i2i
    if pipe_t2i is None:
        print("Loading AI Models into VRAM...")
        pipe_t2i = StableDiffusionPipeline.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16, safety_checker=None
        )
        
        pipe_i2i = StableDiffusionImg2ImgPipeline(
            vae=pipe_t2i.vae,
            text_encoder=pipe_t2i.text_encoder,
            tokenizer=pipe_t2i.tokenizer,
            unet=pipe_t2i.unet,
            scheduler=pipe_t2i.scheduler,
            safety_checker=None,
            feature_extractor=pipe_t2i.feature_extractor,
        )

        # Scheduler Optimization
        pipe_t2i.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe_t2i.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++", final_sigmas_type="sigma_min"
        )
        pipe_i2i.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe_i2i.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++", final_sigmas_type="sigma_min"
        )

        pipe_t2i = pipe_t2i.to("cuda")
        pipe_i2i = pipe_i2i.to("cuda")
        pipe_t2i.enable_attention_slicing()
        pipe_i2i.enable_attention_slicing()
        pipe_t2i.enable_vae_slicing()
        pipe_i2i.enable_vae_slicing()
        print("Models Loaded Successfully!")
    return pipe_t2i, pipe_i2i

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    try:
        t2i, i2i = get_pipes()
        
        prompt = request.form.get('prompt')
        strength = float(request.form.get('strength', 0.55))
        image_file = request.files.get('image')
        
        final_prompt = f"{prompt}, {QUALITY_TAGS}"
        first_word = "".join(x for x in (prompt.split()[0] if prompt.strip() else "image") if x.isalnum())
        filename = f"coreline_web_{first_word}_{int(time.time())}.png"
        save_path = os.path.join(OUTPUT_DIR, filename)

        if image_file:
            # Img2Img
            init_image = Image.open(image_file).convert("RGB")
            init_image = init_image.resize((512, 512))
            image = i2i(
                prompt=final_prompt,
                image=init_image,
                negative_prompt=NEGATIVE_PROMPT,
                num_inference_steps=35,
                guidance_scale=7.5,
                strength=strength
            ).images[0]
        else:
            # Text2Img
            image = t2i(
                prompt=final_prompt,
                negative_prompt=NEGATIVE_PROMPT,
                num_inference_steps=35,
                guidance_scale=7.5
            ).images[0]

        image.save(save_path)
        
        # Binary data for preview
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        return jsonify({
            'success': True,
            'image': f"data:image/png;base64,{img_str}",
            'filename': filename,
            'path': save_path
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == "__main__":
    # Warm up models on start
    # get_pipes() 
    app.run(host='0.0.0.0', port=5000, debug=False)
