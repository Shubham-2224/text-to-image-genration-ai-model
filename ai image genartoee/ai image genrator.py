from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
import torch
from PIL import Image
import os
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Use DreamShaper 8 - One of the best high-quality SD 1.5 models for realistic and artistic results
model_id = os.getenv("MODEL_ID", "Lykon/dreamshaper-8")

print(f"Loading High-Quality Model ({model_id})...")
pipe_t2i = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    safety_checker=None  # Disable to save VRAM and avoid black images
)

# Shared components for Image-to-Image (saves VRAM)
pipe_i2i = StableDiffusionImg2ImgPipeline(
    vae=pipe_t2i.vae,
    text_encoder=pipe_t2i.text_encoder,
    tokenizer=pipe_t2i.tokenizer,
    unet=pipe_t2i.unet,
    scheduler=pipe_t2i.scheduler,
    safety_checker=None,
    feature_extractor=pipe_t2i.feature_extractor,
)

# Use DPM++ 2M Karras - The gold standard for high detail & sharpness
pipe_t2i.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe_t2i.scheduler.config, 
    use_karras_sigmas=True, 
    algorithm_type="dpmsolver++",
    final_sigmas_type="sigma_min"
)
pipe_i2i.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe_i2i.scheduler.config, 
    use_karras_sigmas=True,
    algorithm_type="dpmsolver++",
    final_sigmas_type="sigma_min"
)

# Move to GPU and enable every possible optimization for RTX 2050 (4GB VRAM)
pipe_t2i = pipe_t2i.to("cuda")
pipe_i2i = pipe_i2i.to("cuda")
pipe_t2i.enable_attention_slicing()
pipe_i2i.enable_attention_slicing()
pipe_t2i.enable_vae_slicing()
pipe_i2i.enable_vae_slicing()

# Perfect Quality Settings
QUALITY_TAGS = "masterpiece, best quality, highly detailed, sharp focus, 8k, ultra-detailed, professional photography"
NEGATIVE_PROMPT = "lowres, bad quality, blurry, distorted, deformed, watermark, signature, text, bad anatomy, out of focus, grainy, cartoon, drawing, sketch, poor rendering, low resolution, bad proportions, mutation, missing limbs"
GUIDANCE_SCALE = 7.5
STEPS = 35
STRENGTH = 0.55  # Balanced for Img2Img (keeps shape but adds detail)

print("\nAI Image Generator is ready! (Type 'exit' to quit)")

while True:
    print("\n" + "="*50)
    image_path = input("Enter Image Path (Optional, or drag image here, or press Enter for Text only): ").strip().strip('"')
    
    if image_path.lower() in ['exit', 'quit']:
        break
        
    prompt = input("Enter your prompt for changes: ")
    if prompt.lower() in ['exit', 'quit']:
        break

    # Set output directory
    output_dir = os.getenv("OUTPUT_DIR", r"C:\Users\SHUBHAM\OneDrive\Desktop\ai image genrator\output")
    os.makedirs(output_dir, exist_ok=True)

    # Filename generation
    first_word = "".join(x for x in (prompt.split()[0] if prompt.strip() else "image") if x.isalnum())
    filename = f"{first_word}_{int(time.time())}.png"
    save_path = os.path.join(output_dir, filename)

    try:
        # Auto-enhance the prompt with quality tags
        final_prompt = f"{prompt}, {QUALITY_TAGS}"
        
        if image_path and os.path.exists(image_path):
            print(f"🔄 Mode: Image-to-Image | Enhancing: {os.path.basename(image_path)}")
            init_image = Image.open(image_path).convert("RGB")
            init_image = init_image.resize((512, 512)) # Standardize size

            image = pipe_i2i(
                prompt=final_prompt,
                image=init_image,
                negative_prompt=NEGATIVE_PROMPT,
                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE_SCALE,
                strength=STRENGTH
            ).images[0]
        else:
            print("🎨 Mode: Text-to-Image (High Quality)")
            image = pipe_t2i(
                prompt=final_prompt,
                negative_prompt=NEGATIVE_PROMPT,
                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE_SCALE
            ).images[0]

        image.save(save_path)
        print(f"✅ Perfect! Saved as: {filename}")
        print(f"📍 Location: {output_dir}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

print("Exiting...")