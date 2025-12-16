"""
PGCap: Post-hoc Grounding for Visually-Faithful Image Captioning
Complete implementation of the framework described in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    get_linear_schedule_with_warmup
)
from peft import LoraConfig, get_peft_model, TaskType
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import numpy as np
from PIL import Image
from typing import List, Tuple, Dict, Optional
import spacy
from tqdm import tqdm
import json


class GroundednessScoreModule:
    """
    Computes the Groundedness Score (GS) for each token using Grad-CAM.
    Implements Algorithm 2 from the paper.
    """
    
    def __init__(
        self, 
        model, 
        target_layer_name: str = "blocks[-1].norm1",
        top_k_percentile: float = 10.0,
        device: str = "cuda"
    ):
        """
        Args:
            model: The base LVLM model
            target_layer_name: Name of the target layer for Grad-CAM
            top_k_percentile: Percentage of top patches to consider (k in paper)
            device: Device to run computations on
        """
        self.model = model
        self.target_layer_name = target_layer_name
        self.top_k_percentile = top_k_percentile
        self.device = device
        
        # Get the target layer for Grad-CAM
        self.target_layer = self._get_target_layer()
        
        # Initialize hooks for capturing activations and gradients
        self.activations = {}
        self.gradients = {}
        self._register_hooks()
        
    def _get_target_layer(self):
        """Get the target layer from the model based on layer name."""
        # This is model-specific; adjust based on your LVLM architecture
        # For ViT-based encoders, target the final norm layer
        
        print("\n" + "="*60)
        print("🔍 VISION ENCODER DETECTION - ENHANCED DEBUGGING")
        print("="*60)
        print(f"Model type: {type(self.model)}")
        print(f"Model class: {self.model.__class__.__name__}")
        
        def traverse_model(module, path="model"):
            """Helper to find vision encoder layers."""
            print(f"\n→ Starting vision encoder search...")
            try:
                # Get the actual model (handle wrappers)
                actual_model = self.model
                print(f"  Initial model: {type(actual_model)}")
                
                if hasattr(self.model, 'model'):
                    actual_model = self.model.model
                    print(f"  Unwrapped to: {type(actual_model)}")
                
                # Try to get vision_tower via method call (LLaVA style)
                vision_tower = None
                if hasattr(actual_model, 'get_vision_tower'):
                    vision_tower = actual_model.get_vision_tower()
                    print(f"Got vision tower via get_vision_tower() method: {type(vision_tower)}")
                elif hasattr(actual_model, 'vision_tower'):
                    vision_tower = actual_model.vision_tower
                    print(f"Got vision tower via attribute: {type(vision_tower)}")
                
                # If we have vision_tower, navigate to the encoder
                if vision_tower is not None:
                    # Check if vision_tower is a list/ModuleList (LLaVA sometimes wraps it)
                    if hasattr(vision_tower, '__len__') and hasattr(vision_tower, '__getitem__'):
                        print(f"vision_tower is a sequence with length: {len(vision_tower)}")
                        if len(vision_tower) > 0:
                            vision_tower = vision_tower[0]
                            print(f"Using vision_tower[0]: {type(vision_tower)}")
                    
                    # Check if vision_tower has another vision_tower (double nesting)
                    if hasattr(vision_tower, 'vision_tower'):
                        vision_tower = vision_tower.vision_tower
                        print(f"Found nested vision_tower: {type(vision_tower)}")
                    
                    # Navigate to vision model encoder
                    if hasattr(vision_tower, 'vision_model'):
                        vision_model = vision_tower.vision_model
                        print(f"Found vision_model: {type(vision_model)}")
                        if hasattr(vision_model, 'encoder'):
                            encoder = vision_model.encoder
                            print(f"Found encoder with {len(encoder.layers)} layers")
                            if hasattr(encoder, 'layers') and len(encoder.layers) > 0:
                                last_layer = encoder.layers[-1]
                                # Try different normalization layer names
                                for norm_name in ['layer_norm1', 'norm1', 'ln_1', 'layernorm']:
                                    if hasattr(last_layer, norm_name):
                                        print(f"✓ Found vision encoder at: vision_tower.vision_model.encoder.layers[-1].{norm_name}")
                                        return getattr(last_layer, norm_name)
                
                # Try InstructBLIP-style architecture
                if hasattr(actual_model, 'visual_encoder'):
                    visual_encoder = actual_model.visual_encoder
                    if hasattr(visual_encoder, 'blocks') and len(visual_encoder.blocks) > 0:
                        last_block = visual_encoder.blocks[-1]
                        for norm_name in ['norm1', 'layer_norm1', 'ln_1']:
                            if hasattr(last_block, norm_name):
                                print(f"✓ Found vision encoder at: model.visual_encoder.blocks[-1].{norm_name}")
                                return getattr(last_block, norm_name)
                
                # Try CLIP-style direct access
                if hasattr(actual_model, 'vision_model'):
                    vision_model = actual_model.vision_model
                    if hasattr(vision_model, 'encoder'):
                        encoder = vision_model.encoder
                        if hasattr(encoder, 'layers') and len(encoder.layers) > 0:
                            last_layer = encoder.layers[-1]
                            for norm_name in ['layer_norm1', 'norm1', 'ln_1']:
                                if hasattr(last_layer, norm_name):
                                    print(f"✓ Found vision encoder at: model.vision_model.encoder.layers[-1].{norm_name}")
                                    return getattr(last_layer, norm_name)
                
            except (AttributeError, IndexError, TypeError) as e:
                print(f"Error traversing model: {e}")
            
            return None
        
        target_layer = traverse_model(self.model)
        
        if target_layer is None:
            # Print model structure for debugging
            print("\n" + "="*60)
            print("❌ ERROR: Could not find vision encoder")
            print("="*60)
            print("\n📋 Model Structure Analysis:")
            print(f"  Model type: {type(self.model)}")
            print(f"  Model class: {self.model.__class__.__name__}")
            
            # Check for wrapped model
            actual_model = self.model
            if hasattr(self.model, 'model'):
                actual_model = self.model.model
                print(f"\n  Unwrapped model type: {type(actual_model)}")
                print(f"  Unwrapped class: {actual_model.__class__.__name__}")
            
            # List all attributes
            all_attrs = [a for a in dir(actual_model) if not a.startswith('_')]
            print(f"\n  Total attributes: {len(all_attrs)}")
            print(f"  First 30 attributes: {all_attrs[:30]}")
            
            # Find vision-related attributes
            vision_attrs = [a for a in all_attrs if 'vision' in a.lower()]
            print(f"\n  Vision-related attributes: {vision_attrs if vision_attrs else 'None found'}")
            
            # Check for get_vision_tower method
            if hasattr(actual_model, 'get_vision_tower'):
                print(f"\n  ✓ Has get_vision_tower() method")
                try:
                    vt = actual_model.get_vision_tower()
                    print(f"    get_vision_tower() returned: {type(vt)}")
                    print(f"    Is it a list/sequence? {hasattr(vt, '__len__')}")
                    if hasattr(vt, '__len__'):
                        print(f"    Length: {len(vt)}")
                except Exception as e:
                    print(f"    Error calling get_vision_tower(): {e}")
            
            # Try to inspect vision_tower attribute if it exists
            if hasattr(actual_model, 'vision_tower'):
                vt = actual_model.vision_tower
                print(f"\n  ✓ Has vision_tower attribute")
                print(f"    Type: {type(vt)}")
                print(f"    Class: {vt.__class__.__name__}")
                print(f"    Is list/sequence? {hasattr(vt, '__len__')}")
                if hasattr(vt, '__len__'):
                    print(f"    Length: {len(vt)}")
                    if len(vt) > 0:
                        print(f"    First element type: {type(vt[0])}")
                
                # Show attributes of vision_tower
                vt_attrs = [a for a in dir(vt) if not a.startswith('_')]
                print(f"    Attributes (first 20): {vt_attrs[:20]}")
            
            print("\n" + "="*60)
            print("💡 Please share this output to help diagnose the issue")
            print("="*60)
            
            raise ValueError(
                "Could not find vision encoder in model. "
                "Please check the model structure printed above and update the path detection logic."
            )
        
        return target_layer
    
    def _register_hooks(self):
        """Register forward and backward hooks to capture activations and gradients."""
        def forward_hook(module, input, output):
            self.activations['value'] = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients['value'] = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)
    
    def compute_saliency_map(
        self, 
        image: torch.Tensor, 
        token_idx: int,
        logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Grad-CAM saliency map for a specific token.
        
        Args:
            image: Input image tensor
            token_idx: Index of the token to compute saliency for
            logits: Model output logits
            
        Returns:
            Saliency map M_i as defined in the paper
        """
        # Get the logit for the target token
        target_logit = logits[0, token_idx]
        
        # Backward pass to get gradients
        # Handle wrapper objects - get the actual model
        actual_model = self.model
        if hasattr(self.model, 'model'):
            actual_model = self.model.model
        
        actual_model.zero_grad()
        target_logit.backward(retain_graph=True)
        
        # Get activations and gradients
        activations = self.activations['value']  # Shape: [B, P, D_v]
        gradients = self.gradients['value']      # Shape: [B, P, D_v]
        
        # Compute importance weights α_k^c by global average pooling
        # α_k^c = (1/P) * Σ(∂y_i^c / ∂A_p^k)
        alpha = gradients.mean(dim=1, keepdim=True)  # Shape: [B, 1, D_v]
        
        # Compute saliency map: M_i = ReLU(Σ_k α_k^c * A^k)
        saliency_map = F.relu((alpha * activations).sum(dim=-1))  # Shape: [B, P]
        
        return saliency_map.squeeze(0)  # Shape: [P]
    
    def compute_groundedness_score(
        self, 
        saliency_map: torch.Tensor
    ) -> float:
        """
        Compute the Groundedness Score (GS) from a saliency map.
        
        GS(t_i) = Σ_{p ∈ TopK(M_i)} M_i(p) / Σ_{p=1}^P M_i(p)
        
        Args:
            saliency_map: Saliency map M_i for token t_i
            
        Returns:
            Groundedness Score (0 to 1)
        """
        # Total energy
        total_energy = saliency_map.sum()
        
        if total_energy == 0:
            return 0.0
        
        # Get top-k% patches
        num_patches = saliency_map.numel()
        k = int(num_patches * (self.top_k_percentile / 100.0))
        k = max(1, k)  # Ensure at least 1 patch
        
        # Get indices of top-k patches
        top_k_values, _ = torch.topk(saliency_map.flatten(), k)
        top_k_energy = top_k_values.sum()
        
        # Compute GS
        gs = (top_k_energy / total_energy).item()
        
        return gs
    
    def __call__(
        self, 
        image: torch.Tensor,
        token_idx: int,
        logits: torch.Tensor
    ) -> float:
        """
        Compute Groundedness Score for a token.
        
        Args:
            image: Input image
            token_idx: Index of token to evaluate
            logits: Model output logits
            
        Returns:
            Groundedness Score
        """
        saliency_map = self.compute_saliency_map(image, token_idx, logits)
        gs = self.compute_groundedness_score(saliency_map)
        return gs


class ObjectTokenIdentifier:
    """
    Identifies object nouns in generated captions using spaCy.
    """
    
    def __init__(self):
        # Load spaCy model for POS tagging
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spaCy model...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")
    
    def identify_object_nouns(self, caption: str) -> List[int]:
        """
        Identify indices of object noun tokens in caption.
        
        Args:
            caption: Generated caption text
            
        Returns:
            List of token indices corresponding to nouns
        """
        doc = self.nlp(caption)
        object_indices = []
        
        for token in doc:
            # Consider nouns (NN, NNS) and proper nouns (NNP, NNPS)
            if token.pos_ in ['NOUN', 'PROPN']:
                object_indices.append(token.i)
        
        return object_indices


class LoRARewriterModule(nn.Module):
    """
    Lightweight LoRA-based re-writer module for hallucination correction.
    Implements the correction phase described in the paper.
    """
    
    def __init__(
        self,
        base_model_name: str = "gpt2",
        lora_rank: int = 8,
        lora_alpha: int = 16,
        num_layers: int = 2,
        device: str = "cuda"
    ):
        """
        Args:
            base_model_name: Base language model to use
            lora_rank: Rank r for LoRA decomposition
            lora_alpha: Scaling factor α for LoRA
            num_layers: Number of decoder layers
            device: Device to run on
        """
        super().__init__()
        
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        
        # Add special tokens for hallucination markers
        special_tokens = {'additional_special_tokens': ['[HAL]', '[OK]']}
        self.tokenizer.add_special_tokens(special_tokens)
        
        # Set padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load base model
        # Use float32 for consistency
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float32
        )
        
        # Resize embeddings for new tokens
        self.base_model.resize_token_embeddings(len(self.tokenizer))
        
        # Configure LoRA
        # GPT-2 uses 'c_attn' for combined QKV projection, or we can target all linear layers
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=["c_attn", "c_proj"],  # GPT-2 attention projection layers
            lora_dropout=0.1,
            bias="none"
        )
        
        # Apply LoRA to model
        self.model = get_peft_model(self.base_model, lora_config)
        self.model.to(device)
    
    def prepare_input(
        self, 
        caption: str, 
        hallucination_mask: List[int]
    ) -> str:
        """
        Prepare input sequence: [t_1, t_2, ..., t_N; h_1, h_2, ..., h_N]
        
        Args:
            caption: Initial caption with tokens
            hallucination_mask: Binary mask (1=hallucination, 0=grounded)
            
        Returns:
            Formatted input string
        """
        tokens = caption.split()
        
        # Build marked caption
        marked_tokens = []
        for token, is_hal in zip(tokens, hallucination_mask):
            if is_hal:
                marked_tokens.append(f"[HAL]{token}")
            else:
                marked_tokens.append(f"[OK]{token}")
        
        input_text = " ".join(marked_tokens)
        prompt = f"Correct the following caption by removing or replacing hallucinated objects: {input_text}\nCorrected caption:"
        
        return prompt
    
    def generate_corrected_caption(
        self,
        caption: str,
        hallucination_mask: List[int],
        max_length: int = 50
    ) -> str:
        """
        Generate corrected caption given initial caption and hallucination mask.
        
        Args:
            caption: Initial caption
            hallucination_mask: Binary hallucination mask
            max_length: Maximum length of generated caption
            
        Returns:
            Corrected caption
        """
        # Prepare input
        input_text = self.prepare_input(caption, hallucination_mask)
        
        # Tokenize
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        # Move to device and ensure correct dtype
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Ensure model is in eval mode
        self.model.eval()
        
        # Generate without mixed precision
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length + inputs['input_ids'].shape[1],
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
                temperature=0.7,
                top_p=0.9
            )
        
        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract corrected caption (after "Corrected caption:")
        if "Corrected caption:" in generated_text:
            corrected = generated_text.split("Corrected caption:")[-1].strip()
        else:
            corrected = generated_text.strip()
        
        return corrected
    
    def forward(self, input_ids, attention_mask, labels=None):
        """Forward pass for training."""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        return outputs


class PGCapFramework:
    """
    Main PGCap Framework implementing Algorithm 1.
    Integrates groundedness scoring and LoRA-based correction.
    """
    
    def __init__(
        self,
        base_lvlm,
        groundedness_threshold: float = 0.35,
        top_k_percentile: float = 10.0,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        device: str = "cuda"
    ):
        """
        Args:
            base_lvlm: Pre-trained LVLM (e.g., LLaVA, InstructBLIP)
            groundedness_threshold: Threshold τ for hallucination detection
            top_k_percentile: Top-k% for GS calculation
            lora_rank: LoRA rank
            lora_alpha: LoRA alpha
            device: Device to run on
        """
        self.base_lvlm = base_lvlm
        self.device = device
        self.threshold = groundedness_threshold
        
        # Initialize components
        self.gs_module = GroundednessScoreModule(
            model=base_lvlm,
            top_k_percentile=top_k_percentile,
            device=device
        )
        
        self.object_identifier = ObjectTokenIdentifier()
        
        self.rewriter = LoRARewriterModule(
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            device=device
        )
        
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """
        Encode image using vision encoder.
        
        Args:
            image: PIL Image
            
        Returns:
            Visual embeddings Z
        """
        # This is model-specific - adjust for your LVLM
        # Example for LLaVA-style models
        if hasattr(self.base_lvlm, 'encode_images'):
            image_tensor = self.base_lvlm.image_processor.preprocess(
                image, 
                return_tensors='pt'
            )['pixel_values'].to(self.device)
            
            with torch.no_grad():
                image_embeddings = self.base_lvlm.encode_images(image_tensor)
            
            return image_embeddings
        else:
            raise NotImplementedError("Image encoding not implemented for this model")
    
    def generate_initial_caption_from_embeddings(
        self, 
        image_embeddings: torch.Tensor,
        max_length: int = 50
    ) -> Tuple[str, torch.Tensor]:
        """
        Generate initial caption using base LVLM from pre-encoded embeddings.
        This is a fallback method for models that support it.
        
        Args:
            image_embeddings: Encoded image features
            max_length: Maximum caption length
            
        Returns:
            Tuple of (caption_text, logits)
        """
        # Model-specific generation - adjust for your LVLM
        with torch.no_grad():
            outputs = self.base_lvlm.generate(
                image_embeddings,
                max_length=max_length,
                num_beams=1,  # Greedy decoding as per paper
                output_scores=True,
                return_dict_in_generate=True
            )
        
        caption_ids = outputs.sequences[0]
        logits = torch.stack(outputs.scores, dim=1)  # [1, seq_len, vocab_size]
        
        # Decode caption
        if hasattr(self.base_lvlm, 'tokenizer'):
            caption = self.base_lvlm.tokenizer.decode(
                caption_ids, 
                skip_special_tokens=True
            )
        else:
            raise NotImplementedError("Tokenizer not found in model")
        
        return caption, logits
    
    def compute_hallucination_mask(
        self,
        image: Image.Image,
        caption: str,
        logits: torch.Tensor
    ) -> List[int]:
        """
        Compute hallucination mask H for caption tokens.
        
        Args:
            image: Input image
            caption: Generated caption
            logits: Model logits
            
        Returns:
            Binary hallucination mask (1=hallucination, 0=grounded)
        """
        # Identify object nouns
        object_token_indices = self.object_identifier.identify_object_nouns(caption)
        
        # Prepare image tensor
        image_tensor = self.base_lvlm.image_processor.preprocess(
            image,
            return_tensors='pt'
        )['pixel_values'].to(self.device)
        
        # Initialize mask (all tokens are grounded by default)
        tokens = caption.split()
        hallucination_mask = [0] * len(tokens)
        
        # Compute GS for each object token
        for token_idx in object_token_indices:
            if token_idx >= len(tokens):
                continue
            
            # Check if logits have gradients (required for Grad-CAM)
            if logits is None or not logits.requires_grad:
                # Fallback: mark all object nouns as potential hallucinations
                # This is a simplified heuristic when Grad-CAM is not available
                hallucination_mask[token_idx] = 1
                continue
            
            # Compute Groundedness Score using Grad-CAM
            try:
                gs = self.gs_module(
                    image=image_tensor,
                    token_idx=token_idx,
                    logits=logits
                )
                
                # Flag as hallucination if below threshold
                if gs < self.threshold:
                    hallucination_mask[token_idx] = 1
            except RuntimeError as e:
                # If Grad-CAM fails, use fallback heuristic
                if "does not require grad" in str(e):
                    hallucination_mask[token_idx] = 1
                else:
                    raise
        
        return hallucination_mask
    
    def generate_with_gradients(
        self,
        image: Image.Image,
        max_length: int = 50
    ) -> tuple:
        """
        Generate caption with gradient tracking for Grad-CAM.
        
        This method performs a custom forward pass through LLaVA,
        keeping gradients enabled to compute Grad-CAM scores.
        
        Args:
            image: Input image
            max_length: Maximum caption length
            
        Returns:
            tuple: (caption_text, logits_with_gradients)
        """
        from llava.mm_utils import process_images, tokenizer_image_token
        from llava.constants import IMAGE_TOKEN_INDEX
        
        # Get model components
        model = self.base_lvlm.model
        tokenizer = self.base_lvlm.tokenizer
        image_processor = self.base_lvlm.image_processor
        
        # Prepare prompt
        prompt = "USER: <image>\nDescribe this image in detail. ASSISTANT:"
        
        # Process image
        image_tensor = process_images([image], image_processor, model.config)
        image_tensor = image_tensor.to(self.device, dtype=torch.float32)
        
        # Tokenize prompt
        input_ids = tokenizer_image_token(
            prompt,
            tokenizer,
            IMAGE_TOKEN_INDEX,
            return_tensors='pt'
        ).unsqueeze(0).to(self.device)
        
        # Enable gradient tracking
        model.train()  # Set to train mode to enable gradients
        
        # Forward pass with gradients
        with torch.set_grad_enabled(True):
            # Encode image
            image_features = model.get_model().get_vision_tower()(image_tensor)
            image_features = model.get_model().mm_projector(image_features)
            
            # Prepare inputs
            attention_mask = torch.ones_like(input_ids)
            
            # Generate with gradients (manual autoregressive generation)
            generated_ids = []
            past_key_values = None
            current_input_ids = input_ids
            logits_list = []
            
            for step in range(max_length):
                # Forward pass
                outputs = model(
                    input_ids=current_input_ids,
                    attention_mask=attention_mask,
                    images=image_tensor if step == 0 else None,
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True
                )
                
                # Get next token logits
                next_token_logits = outputs.logits[:, -1, :]
                logits_list.append(next_token_logits)
                
                # Sample next token (greedy)
                next_token_id = torch.argmax(next_token_logits, dim=-1)
                generated_ids.append(next_token_id.item())
                
                # Check for EOS
                if next_token_id.item() == tokenizer.eos_token_id:
                    break
                
                # Prepare next input
                current_input_ids = next_token_id.unsqueeze(0).unsqueeze(0)
                attention_mask = torch.cat([
                    attention_mask,
                    torch.ones((1, 1), device=self.device, dtype=attention_mask.dtype)
                ], dim=1)
                past_key_values = outputs.past_key_values
            
            # Stack logits (keep gradients)
            logits = torch.stack(logits_list, dim=1)  # [batch, seq_len, vocab_size]
            
        # Decode caption
        caption = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # Return to eval mode
        model.eval()
        
        return caption, logits
    
    def __call__(
        self, 
        image: Image.Image,
        return_intermediate: bool = False,
        use_gradcam: bool = True
    ) -> str:
        """
        Complete PGCap pipeline (Algorithm 1).
        
        Args:
            image: Input image
            return_intermediate: If True, return intermediate results
            use_gradcam: If True, use proper Grad-CAM (slower but more accurate)
            
        Returns:
            Final corrected caption (or dict if return_intermediate=True)
        """
        # Step 1: Generate initial caption with gradient tracking
        if use_gradcam:
            try:
                initial_caption, logits = self.generate_with_gradients(image, max_length=50)
            except Exception as e:
                print(f"Warning: Grad-CAM generation failed ({e}), falling back to standard generation")
                use_gradcam = False
        
        if not use_gradcam:
            # Fallback: standard generation without gradients
            if hasattr(self.base_lvlm, 'generate_caption'):
                initial_caption = self.base_lvlm.generate_caption(image, max_length=50)
                logits = self.base_lvlm.get_logits()
                if logits is None:
                    vocab_size = len(self.base_lvlm.tokenizer)
                    logits = torch.zeros(1, 1, vocab_size)
            else:
                image_embeddings = self.encode_image(image)
                initial_caption, logits = self.generate_initial_caption_from_embeddings(image_embeddings)
        
        # Step 3: Compute hallucination mask
        hallucination_mask = self.compute_hallucination_mask(
            image,
            initial_caption,
            logits
        )
        
        # Step 4: Generate corrected caption
        final_caption = self.rewriter.generate_corrected_caption(
            initial_caption,
            hallucination_mask
        )
        
        if return_intermediate:
            return {
                'initial_caption': initial_caption,
                'hallucination_mask': hallucination_mask,
                'final_caption': final_caption,
                'num_hallucinations': sum(hallucination_mask),
                'used_gradcam': use_gradcam
            }
        
        return final_caption


class PGCapTrainer:
    """
    Trainer for the LoRA Re-writer module.
    """
    
    def __init__(
        self,
        rewriter: LoRARewriterModule,
        learning_rate: float = 2e-5,
        num_epochs: int = 5,
        batch_size: int = 16,
        device: str = "cuda"
    ):
        """
        Args:
            rewriter: LoRA Re-writer module
            learning_rate: Learning rate
            num_epochs: Number of training epochs
            batch_size: Batch size
            device: Device to train on
        """
        self.rewriter = rewriter
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.device = device
        
        # Optimizer (AdamW as per paper)
        self.optimizer = torch.optim.AdamW(
            self.rewriter.model.parameters(),
            lr=learning_rate
        )
    
    def prepare_training_data(
        self,
        dataset: List[Dict]
    ) -> DataLoader:
        """
        Prepare training data.
        
        Args:
            dataset: List of dicts with 'initial_caption', 'mask', 'ground_truth'
            
        Returns:
            DataLoader
        """
        class CaptionDataset(Dataset):
            def __init__(self, data, tokenizer):
                self.data = data
                self.tokenizer = tokenizer
            
            def __len__(self):
                return len(self.data)
            
            def __getitem__(self, idx):
                item = self.data[idx]
                return {
                    'initial_caption': item['initial_caption'],
                    'mask': item['mask'],
                    'ground_truth': item['ground_truth']
                }
        
        dataset_obj = CaptionDataset(dataset, self.rewriter.tokenizer)
        
        dataloader = DataLoader(
            dataset_obj,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4
        )
        
        return dataloader
    
    def train(self, train_dataloader: DataLoader):
        """
        Train the re-writer module.
        
        Args:
            train_dataloader: Training data loader
        """
        self.rewriter.model.train()
        
        # Setup learning rate scheduler
        total_steps = len(train_dataloader) * self.num_epochs
        scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )
        
        for epoch in range(self.num_epochs):
            total_loss = 0
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
            
            for batch in progress_bar:
                # Prepare inputs
                input_texts = []
                target_texts = []
                
                for i in range(len(batch['initial_caption'])):
                    input_text = self.rewriter.prepare_input(
                        batch['initial_caption'][i],
                        batch['mask'][i]
                    )
                    # For causal LM, concatenate input and target
                    combined_text = input_text + " " + batch['ground_truth'][i]
                    input_texts.append(combined_text)
                    target_texts.append(batch['ground_truth'][i])
                
                # Tokenize combined input
                inputs = self.rewriter.tokenizer(
                    input_texts,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(self.device)
                
                # Create labels: -100 for input portion, actual tokens for target portion
                labels = inputs['input_ids'].clone()
                
                # For each sample, find where the target starts and mask everything before it
                for i, (input_text, target_text) in enumerate(zip(input_texts, target_texts)):
                    # Tokenize input and target separately to find the boundary
                    input_only_len = len(self.rewriter.tokenizer.encode(input_text.replace(" " + target_text, "")))
                    # Mask the input portion
                    labels[i, :input_only_len] = -100
                
                # Also mask padding tokens
                labels[labels == self.rewriter.tokenizer.pad_token_id] = -100
                
                # Forward pass
                outputs = self.rewriter.model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    labels=labels
                )
                
                loss = outputs.loss
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.rewriter.model.parameters(), 1.0)
                self.optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                progress_bar.set_postfix({'loss': loss.item()})
            
            avg_loss = total_loss / len(train_dataloader)
            print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
    
    def save_model(self, path: str):
        """Save the trained re-writer model."""
        self.rewriter.model.save_pretrained(path)
        self.rewriter.tokenizer.save_pretrained(path)
    
    def load_model(self, path: str):
        """Load a trained re-writer model."""
        self.rewriter.model = self.rewriter.model.from_pretrained(path)
        self.rewriter.tokenizer = AutoTokenizer.from_pretrained(path)


# Example usage and evaluation functions
def evaluate_on_coco(pgcap_model, coco_dataset, output_file: str):
    """
    Evaluate PGCap on COCO Captions dataset.
    """
    results = []
    
    for item in tqdm(coco_dataset, desc="Evaluating on COCO"):
        image = item['image']
        image_id = item['image_id']
        
        # Generate caption
        output = pgcap_model(image, return_intermediate=True)
        
        results.append({
            'image_id': image_id,
            'caption': output['final_caption'],
            'initial_caption': output['initial_caption'],
            'num_hallucinations': output['num_hallucinations']
        })
    
    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {output_file}")


def main():
    """
    Main function demonstrating PGCap usage.
    """
    print("Initializing PGCap Framework...")
    
    # Load base LVLM (example with LLaVA)
    # Note: You need to implement the actual model loading based on your setup
    # from llava.model import LlavaLlamaForCausalLM
    # base_lvlm = LlavaLlamaForCausalLM.from_pretrained("liuhaotian/llava-v1.5-7b")
    
    # For demonstration, using a placeholder
    base_lvlm = None  # Replace with actual model
    
    # Initialize PGCap
    pgcap = PGCapFramework(
        base_lvlm=base_lvlm,
        groundedness_threshold=0.35,
        top_k_percentile=10.0,
        lora_rank=8,
        lora_alpha=16,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    print("PGCap Framework initialized successfully!")
    
    # Example: Generate caption for an image
    # image = Image.open("example.jpg")
    # caption = pgcap(image)
    # print(f"Generated Caption: {caption}")


if __name__ == "__main__":
    main()
