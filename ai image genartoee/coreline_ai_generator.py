import os
import time
import torch
import threading
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from PIL import Image, ImageTk
import customtkinter as ctk
from tkinter import filedialog, messagebox
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler

# --- Configuration ---
MODEL_ID = os.getenv("MODEL_ID", "Lykon/dreamshaper-8")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", r"C:\Users\SHUBHAM\OneDrive\Desktop\ai image genrator\output")
QUALITY_TAGS = "masterpiece, best quality, highly detailed, sharp focus, 8k, ultra-detailed, professional photography"
NEGATIVE_PROMPT = "lowres, bad quality, blurry, distorted, deformed, watermark, signature, text, bad anatomy, out of focus, grainy, cartoon, drawing, sketch, poor rendering, low resolution, bad proportions, mutation, missing limbs"

# Standard UI Colors
BG_COLOR = "#0f172a"
ACCENT_COLOR = "#3b82f6"
SECONDARY_BG = "#1e293b"

class CorelineAIGenerator(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Window Setup
        self.title("Coreline IT Solution - AI Art Studio")
        self.geometry("900x700")
        self.configure(fg_color=BG_COLOR)
        
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Variables
        self.base_image_path = None
        self.pipe_t2i = None
        self.pipe_i2i = None
        self.is_loading = True

        self.setup_ui()
        
        # Start model loading in background
        threading.Thread(target=self.load_models, daemon=True).start()

    def setup_ui(self):
        # Header
        self.header_label = ctk.CTkLabel(
            self, text="Coreline IT Solution", 
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color=ACCENT_COLOR
        )
        self.header_label.pack(pady=(20, 5))
        
        self.sub_label = ctk.CTkLabel(
            self, text="Advanced AI Image Generation Studio", 
            font=ctk.CTkFont(size=14, slant="italic"),
            text_color="#94a3b8"
        )
        self.sub_label.pack(pady=(0, 20))

        # Main Container
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.pack(fill="both", expand=True, padx=40)

        # Left Side: Controls
        self.control_frame = ctk.CTkFrame(self.main_frame, fg_color=SECONDARY_BG, corner_radius=15, width=400)
        self.control_frame.pack(side="left", fill="both", expand=False, padx=(0, 20), pady=10)
        self.control_frame.pack_propagate(False)

        # Prompt Label
        ctk.CTkLabel(self.control_frame, text="Enter your Prompt:", font=ctk.CTkFont(weight="bold")).pack(pady=(20, 5), padx=20, anchor="w")
        self.prompt_text = ctk.CTkTextbox(self.control_frame, height=120, fg_color="#334155", border_color=ACCENT_COLOR, border_width=1)
        self.prompt_text.pack(fill="x", padx=20, pady=5)

        # Image Upload
        ctk.CTkLabel(self.control_frame, text="Base Image (Optional):", font=ctk.CTkFont(weight="bold")).pack(pady=(20, 5), padx=20, anchor="w")
        self.upload_btn = ctk.CTkButton(
            self.control_frame, 
            text="Choose Image for Img2Img", 
            command=self.select_image,
            fg_color="#475569", 
            hover_color="#64748b"
        )
        self.upload_btn.pack(fill="x", padx=20, pady=5)
        
        self.path_label = ctk.CTkLabel(self.control_frame, text="No image selected", font=ctk.CTkFont(size=11), text_color="#64748b")
        self.path_label.pack(padx=20, anchor="w")

        # Parameters
        ctk.CTkLabel(self.control_frame, text="Creative Strength (for Img2Img):", font=ctk.CTkFont(weight="bold")).pack(pady=(20, 5), padx=20, anchor="w")
        self.strength_slider = ctk.CTkSlider(self.control_frame, from_=0.1, to=1.0, number_of_steps=10)
        self.strength_slider.set(0.55)
        self.strength_slider.pack(fill="x", padx=20, pady=5)

        # Generate Button
        self.generate_btn = ctk.CTkButton(
            self.control_frame, 
            text="INITIALIZING MODELS...", 
            state="disabled",
            height=50,
            font=ctk.CTkFont(size=16, weight="bold"),
            command=self.start_generation
        )
        self.generate_btn.pack(fill="x", padx=20, pady=(40, 20))

        # Right Side: Preview
        self.preview_frame = ctk.CTkFrame(self.main_frame, fg_color=SECONDARY_BG, corner_radius=15)
        self.preview_frame.pack(side="left", fill="both", expand=True, pady=10)
        
        self.preview_label = ctk.CTkLabel(self.preview_frame, text="Generated Art will appear here", font=ctk.CTkFont(size=16))
        self.preview_label.pack(expand=True)

        # Status Bar
        self.status_bar = ctk.CTkLabel(self, text="Status: Starting application...", fg_color="#1e293b", height=30)
        self.status_bar.pack(fill="x", side="bottom")

    def select_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg *.webp")])
        if path:
            self.base_image_path = path
            self.path_label.configure(text=os.path.basename(path), text_color=ACCENT_COLOR)
        else:
            self.base_image_path = None
            self.path_label.configure(text="No image selected", text_color="#64748b")

    def load_models(self):
        try:
            self.update_status("Loading high-quality AI models... please wait.")
            
            self.pipe_t2i = StableDiffusionPipeline.from_pretrained(
                MODEL_ID, torch_dtype=torch.float16, safety_checker=None
            )
            
            self.pipe_i2i = StableDiffusionImg2ImgPipeline(
                vae=self.pipe_t2i.vae,
                text_encoder=self.pipe_t2i.text_encoder,
                tokenizer=self.pipe_t2i.tokenizer,
                unet=self.pipe_t2i.unet,
                scheduler=self.pipe_t2i.scheduler,
                safety_checker=None,
                feature_extractor=self.pipe_t2i.feature_extractor,
            )

            # Scheduler Optimization
            self.pipe_t2i.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipe_t2i.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++", final_sigmas_type="sigma_min"
            )
            self.pipe_i2i.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipe_i2i.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++", final_sigmas_type="sigma_min"
            )

            # Move to Device
            self.pipe_t2i = self.pipe_t2i.to("cuda")
            self.pipe_i2i = self.pipe_i2i.to("cuda")
            self.pipe_t2i.enable_attention_slicing()
            self.pipe_i2i.enable_attention_slicing()
            self.pipe_t2i.enable_vae_slicing()
            self.pipe_i2i.enable_vae_slicing()
            
            self.is_loading = False
            self.generate_btn.configure(text="GENERATE MAGIC", state="normal", fg_color="#10b981", hover_color="#059669")
            self.update_status("Status: Ready to generate!")
        except Exception as e:
            self.update_status(f"Error loading models: {str(e)}")
            messagebox.showerror("Model Loading Failed", f"Could not load AI models: {str(e)}\n\nEnsure CUDA is available.")

    def update_status(self, text):
        self.status_bar.configure(text=text)

    def start_generation(self):
        prompt = self.prompt_text.get("1.0", "end-1c").strip()
        if not prompt:
            messagebox.showwarning("Empty Prompt", "Please enter a description for your art!")
            return
            
        self.generate_btn.configure(state="disabled", text="GENERATING...")
        self.update_status("Generating your masterpiece...")
        
        threading.Thread(target=self.generate_process, args=(prompt,), daemon=True).start()

    def generate_process(self, prompt):
        try:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            final_prompt = f"{prompt}, {QUALITY_TAGS}"
            first_word = "".join(x for x in (prompt.split()[0]) if x.isalnum())
            filename = f"coreline_{first_word}_{int(time.time())}.png"
            save_path = os.path.join(OUTPUT_DIR, filename)

            if self.base_image_path:
                # Img2Img
                init_image = Image.open(self.base_image_path).convert("RGB")
                init_image = init_image.resize((512, 512))
                image = self.pipe_i2i(
                    prompt=final_prompt,
                    image=init_image,
                    negative_prompt=NEGATIVE_PROMPT,
                    num_inference_steps=35,
                    guidance_scale=7.5,
                    strength=self.strength_slider.get()
                ).images[0]
            else:
                # Text2Img
                image = self.pipe_t2i(
                    prompt=final_prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    num_inference_steps=35,
                    guidance_scale=7.5
                ).images[0]

            image.save(save_path)
            self.show_preview(image)
            self.update_status(f"Success! Saved to Desktop/ai image genrator/output")
            
        except Exception as e:
            messagebox.showerror("Generation Error", str(e))
            self.update_status("Error occurred during generation.")
        finally:
            self.generate_btn.configure(state="normal", text="GENERATE MAGIC")

    def show_preview(self, pil_image):
        # Resize for preview
        preview_size = (500, 500)
        pil_image.thumbnail(preview_size)
        
        ctk_image = ctk.CTkImage(light_image=pil_image, dark_image=pil_image, size=pil_image.size)
        
        self.preview_label.configure(image=ctk_image, text="")
        self.preview_label.image = ctk_image # Keep reference

if __name__ == "__main__":
    app = CorelineAIGenerator()
    app.mainloop()
