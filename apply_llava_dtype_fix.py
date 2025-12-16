"""
Hotfix: Monkey-patch the load_base_lvlm function to fix dtype issues.
Import this at the top of train_and_evaluate.py
"""

import torch

original_load_base_lvlm = None

def patched_load_base_lvlm(model_name: str, device: str):
    """Patched version that fixes dtypes."""
    print(f"\n{'='*80}")
    print(f"PATCHED load_base_lvlm - FIXING DTYPES")
    print(f"{'='*80}\n")
    
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import get_model_name_from_path
    
    model_path = "liuhaotian/llava-v1.5-7b"
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name=get_model_name_from_path(model_path),
        device=device
    )
    
    # FIX DTYPES HERE
    print("Applying dtype fixes...")
    if hasattr(model, 'model'):
        base_model = model.model
    else:
        base_model = model
    
    # Convert vision tower
    if hasattr(base_model, 'vision_tower'):
        vision_tower = base_model.vision_tower
        if hasattr(vision_tower, 'vision_tower'):
            vision_tower = vision_tower.vision_tower
        if hasattr(vision_tower, 'vision_model'):
            vision_tower.vision_model = vision_tower.vision_model.float()
        print("✓ Converted vision_tower to float32")
    
    # Convert mm_projector
    if hasattr(base_model, 'mm_projector'):
        base_model.mm_projector = base_model.mm_projector.float()
        print("✓ Converted mm_projector to float32")
    
    print(f"{'='*80}\n")
    
    # Continue with original wrapper creation
    class LLaVAWrapper:
        def __init__(self, model, tokenizer, image_processor):
            self.model = model
            self.tokenizer = tokenizer
            self.image_processor = image_processor
            self.device = model.device
            self.last_logits = None
            self.last_output_ids = None
            
        def encode_images(self, images):
            return self.model.encode_images(images)
        
        def generate(self, *args, **kwargs):
            return self.model.generate(*args, **kwargs)
        
        def generate_caption(self, image, max_length=50):
            """Generate caption for an image."""
            from llava.mm_utils import process_images, tokenizer_image_token
            from llava.constants import IMAGE_TOKEN_INDEX
            from PIL import Image as PILImage
            
            if image is None:
                raise ValueError("Image is None")
            
            # Ensure image is PIL
            if not isinstance(image, PILImage.Image):
                if isinstance(image, torch.Tensor):
                    import torchvision.transforms as T
                    to_pil = T.ToPILImage()
                    image = to_pil(image)
                else:
                    raise ValueError(f"Unexpected image type: {type(image)}")
            
            # Process image
            image_tensor = process_images([image], self.image_processor, self.model.config)
            image_tensor = image_tensor.to(self.device, dtype=torch.float16)
            
            # Create prompt
            prompt = "Describe this image in detail."
            if hasattr(self.model.config, 'mm_use_im_start_end') and self.model.config.mm_use_im_start_end:
                prompt = "<im_start><image><im_end>\n" + prompt
            else:
                prompt = "<image>\n" + prompt
            
            # Tokenize
            input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
            if len(input_ids.shape) == 1:
                input_ids = input_ids.unsqueeze(0)
            input_ids = input_ids.to(self.device)
            
            # Generate
            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids,
                    images=image_tensor,
                    max_new_tokens=max_length,
                    use_cache=True,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True
                )
            
            # Extract results
            if hasattr(output_ids, 'sequences'):
                self.last_output_ids = output_ids.sequences
                if hasattr(output_ids, 'scores') and output_ids.scores is not None:
                    self.last_logits = torch.stack(output_ids.scores, dim=1)
                else:
                    self.last_logits = None
                output_ids = output_ids.sequences
            else:
                self.last_output_ids = output_ids
                self.last_logits = None
            
            # Decode
            caption = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
            return caption
        
        def get_logits(self):
            """Get the last generated logits."""
            return self.last_logits
    
    return LLaVAWrapper(model, tokenizer, image_processor)

def apply_patch():
    """Apply the patch to train_and_evaluate module."""
    import train_and_evaluate
    train_and_evaluate.load_base_lvlm = patched_load_base_lvlm
    print("✓ Applied LLaVA dtype fix patch")
