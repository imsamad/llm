#!/usr/bin/env python
# coding: utf-8

# In[37]:


import torch.nn as nn


# In[38]:


GPT_CONFIG_124M = {
    "vocab_size": 50257,    # Vocabulary size
    "context_length": 256, # 1024, Context length
    "emb_dim": 768,         # Embedding dimension
    "n_heads": 12,          # Number of attention heads
    "n_layers": 12,         # Number of layers
    "drop_rate": 0.1,       # Dropout rate
    "qkv_bias": False       # Query-Key-Value bias
}


# #### GPT Model

# In[39]:


from torch.utils.data import Dataset, DataLoader
import torch

import torch.nn as nn

import tiktoken
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_len, stride):
        self.input_ids = []
        self.output_ids = []

        token_ids = tokenizer.encode(txt,allowed_special={"<|endoftext|>"})

        for i in range(0, len(token_ids) - max_len, stride):
            input_chunk = token_ids[i:i+max_len]
            output_chunk = token_ids[i+1:i+max_len+1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.output_ids.append(torch.tensor(output_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.output_ids[idx]


def create_dataloader_v1(txt, batch_size,max_len,stride,shuffle,drop_last,num_workers):
    tokensizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt = txt,tokenizer=tokensizer, max_len=max_len, stride=stride)
    dataloader = DataLoader(dataset,  batch_size=batch_size,shuffle=shuffle,drop_last=drop_last,num_workers=num_workers)
    return dataloader

class LayerNorm(nn.Module):
    def __init__(self, emb_dim,eps = 1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = torch.mean(x, keepdim=True, dim=-1)
        var = torch.var(x, keepdim=True, dim=-1, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.44715 * torch.pow(x, 3))
        ))
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg['emb_dim'], 4 * cfg['emb_dim']),
            GELU(),
            nn.Linear(4 * cfg['emb_dim'],cfg['emb_dim'])            
        )

    def forward(self, x):
        return self.layers(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask",torch.triu(torch.ones(context_length, context_length),diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x) # Shape: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim) 
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        # Splitting each input into different heads so that attention score can be calculated for each head individually.
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        # (b, num_heads, num_tokens, head_dim) @ (b, num_heads, head_dim, num_tokens) -> (b, num_heads, num_tokens, num_tokens)
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head

        # Original mask truncated to the number of tokens and converted to boolean
        mask_bool = self.mask[:num_tokens, :num_tokens].bool().to(x.device)

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # ((b, num_heads, num_tokens, num_tokens) @ (b, num_heads, num_tokens, num_tokens)) -> (b, num_tokens, num_heads, num_tokens)
        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2) 

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec) # optional projection

        return context_vec

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(context_length=cfg['context_length'], d_in=cfg['emb_dim'], d_out=cfg['emb_dim'], dropout=cfg['drop_rate'],num_heads=cfg['n_heads'], qkv_bias=cfg['qkv_bias'])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg['emb_dim'])
        self.norm2 = LayerNorm(cfg['emb_dim'])
        self.drop_shortcut = nn.Dropout(cfg['drop_rate'])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg['vocab_size'],cfg['emb_dim'])
        self.pos_emb = nn.Embedding(cfg['context_length'],cfg['emb_dim'])
        self.drop_emb = nn.Dropout(cfg['drop_rate'])

        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg['n_layers'])])

        self.final_norm = LayerNorm(cfg['emb_dim'])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)

        # ? why seq_len it must be context
        pos_embeds = self.pos_emb(torch.arange(seq_len,  device = in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


# In[40]:


# import os
# import urllib.request

# file_path = "the-verdict.txt"
# url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"

# if not os.path.exists(file_path):
#     with urllib.request.urlopen(url) as response:
#         text = response.read().decode('utf-8')
#     with open(file_path, "w", encoding="utf-8") as file:
#         file.write(text)
# else:
#     with open(file_path, "r", encoding="utf-8") as file:
#         text = file.read()


# In[41]:


# from datasets import load_dataset

# dataset = load_dataset("wikitext", "wikitext-103-raw-v1")
# text = "\n".join(dataset["train"]["text"])


# #### Model helpers

# In[42]:


def text_to_token_ids(text,tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) # add batch dimension
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.view(-1)
    return tokenizer.decode(flat.tolist())

def generate(model, idx, max_new_tokens, context_size, tok_k, temperature,device):

    for _ in range(max_new_tokens):

        # Crop current context if it exceeds the supported context size
        # E.g., if LLM supports only 5 tokens, and the context size is 10
        # then only the last 5 tokens are used as context
        idx_cond = idx[:, -context_size:]

        # Get the predictions
        with torch.no_grad():
            logits = model(idx_cond) ### batch, n_tokens, vocab_size

        # Focus only on the last time step
        # (batch, n_tokens, vocab_size) becomes (batch, vocab_size)
        logits = logits[:, -1, :]  

        top_logits, _ = torch.topk(logits, tok_k,dim=-1)
        min_val = top_logits[:, -1]
        logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(device), logits)
        logits = logits / temperature
        # Apply softmax to get probabilities
        probas = torch.softmax(logits, dim=-1)  # (batch, vocab_size)

        idx_next = torch.multinomial(probas, num_samples=1)  # (batch, 1)

        # Get the idx of the vocab entry with the highest probability value
        # idx_next = torch.argmax(probas, dim=-1, keepdim=True)  # (batch, 1)

        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, n_tokens+1)

    return idx

def generate_and_print_sample(model, tokenizer, device, start_ctx,temperature,tok_k):
    model.eval()
    ctx_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(text=start_ctx, tokenizer = tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate(model=model, idx=encoded, context_size=ctx_size,max_new_tokens=50, device=device,temperature=temperature, tok_k=tok_k)
        decoded_text = token_ids_to_text(token_ids=token_ids, tokenizer=tokenizer)
        print(f"Generated text: ",decoded_text.replace("\n", " "))

    model.train()

def save_model_weights(model, optimiser=None):
    checkpoint = {
        "model_state_dict": model.state_dict()
    }

    if optimiser is not None:
        checkpoint["optimiser_state_dict"] = optimiser.state_dict()

    torch.save(checkpoint, "model_optimiser_path.pth")

def load_model_weights(model,optimiser=None):
    checkpoint = torch.load("model_optimiser_path.pth")


    model.load_state_dict(checkpoint['model_state_dict'])
    if optimiser is not None:
        optimiser.load_state_dict(checkpoint['optimiser_state_dict'])


# #### Model training

# In[43]:


# def calc_loss_batch(model, input_batch, target_batch, device):
#     input_batch, target_batch = input_batch.to(device), target_batch.to(device)
#     logits = model(input_batch)
#     loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), target_batch.flatten())
#     return loss

# def calc_loss_loader(model, data_loader, device, num_batches = None):
#     total_loss = 0
#     if len(data_loader) == 0:
#         return float('nan')
#     elif num_batches is None:
#         num_batches = len(data_loader)
#     else:
#         num_batches = min(len(data_loader), num_batches)

#     for i, (input_batch, target_batch) in enumerate(data_loader):
#         if i < num_batches:
#             loss = calc_loss_batch(model=model, input_batch=input_batch, target_batch=target_batch, device = device)
#             total_loss+=loss
#         else:
#             break    
#     return total_loss/num_batches

# def evaluate_model(model, val_loader, train_loader, device, eval_iter):
#     model.eval()
#     with torch.no_grad():
#         train_loss = calc_loss_loader(model, device=device, num_batches=eval_iter, data_loader=train_loader)
#         val_loss = calc_loss_loader(model, device=device, num_batches=eval_iter, data_loader=val_loader)
#     model.train()
#     return train_loss, val_loss


# def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter, start_ctx, tokenizer,temperature, tok_k):
#     train_losses, val_losses, track_token_seen = [], [], []
#     tokens_seen, global_steps = 0, -1
#     for i in range(num_epochs):
#         model.train()

#         for input_batch, target_batch in train_loader:
#             optimizer.zero_grad()
#             loss = calc_loss_batch(model, input_batch=input_batch, target_batch=target_batch, device=device)
#             loss.backward()
#             optimizer.step()
#             crtTokens = input_batch.numel()
#             global_steps+=1
#             tokens_seen+= crtTokens
#             if global_steps == 0 and i ==0:
#                 generate_and_print_sample(model=model, tokenizer=tokenizer,start_ctx=start_ctx, device=device,temperature=temperature, tok_k=tok_k )

#             if global_steps % eval_freq == 0:
#                 train_loss, val_loss = evaluate_model(eval_iter=eval_iter, device=device,model=model,train_loader=train_loader, val_loader=val_loader)
#                 train_losses.append(train_loss)
#                 val_losses.append(val_loss)
#                 track_token_seen.append(tokens_seen)
#                 print(f"Epoch: {i+1} (Step {global_steps:06d}): "
#                       f"Train loss: {train_loss:.3f}, Val loss: {val_loss:.3f}"
#                       )

#         generate_and_print_sample(model=model, tokenizer=tokenizer,start_ctx=start_ctx, device=device,temperature=temperature, tok_k=tok_k )
#     return train_losses, val_losses, track_token_seen

# split_ratio = 0.90
# split_index = int(split_ratio * len(text))
# test_data = text[split_index:]
# train_data = text[:split_index]

# train_loader = create_dataloader_v1(txt=train_data, 
#                                   batch_size=2,
#                                   max_len = GPT_CONFIG_124M['context_length'],
#                                   drop_last=True,
#                                   num_workers=0,
#                                   stride = GPT_CONFIG_124M['context_length'], 
#                                   shuffle=True
#                                 )

# test_loader = create_dataloader_v1(txt=test_data, 
#                                   batch_size=2,
#                                   max_len = GPT_CONFIG_124M['context_length'],
#                                   drop_last=False,
#                                   num_workers=0,
#                                   stride = GPT_CONFIG_124M['context_length'], 
#                                   shuffle=False
#                                 )
# import time 
# import tiktoken
# start_time = time.time()


# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# torch.manual_seed(123)
# model = GPTModel(GPT_CONFIG_124M).to(device)
# optimiser = torch.optim.AdamW(model.parameters(), lr = 0.004, weight_decay=0.1)
# epochs = 10
# tokenizer = tiktoken.get_encoding("gpt2")
# temperature=0.2
# tok_k=4

# train_losses, val_losses, track_token_seen = train_model_simple(temperature=temperature, tok_k=tok_k, model=model, train_loader=train_loader, val_loader=test_loader, tokenizer=tokenizer, optimizer=optimiser, num_epochs=epochs, eval_freq=5, eval_iter=5, start_ctx="Every effort moves you", device = device)


# end_time = time.time()
# execution_time = (end_time - start_time) / 60
# print(f"Training completed in {execution_time:.2f} minutes.")


# import matplotlib.pyplot as plt
# from matplotlib.ticker import MaxNLocator
# import numpy as np

# def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
#     # Ensure everything is on CPU and in numpy format
#     if isinstance(epochs_seen, torch.Tensor):
#         epochs_seen = epochs_seen.cpu().numpy()
#     tokens_seen = np.array(tokens_seen)
#     train_losses = np.array([float(x) for x in train_losses])
#     val_losses = np.array([float(x) for x in val_losses])

#     fig, ax1 = plt.subplots(figsize=(5, 3))

#     # Plot training and validation loss against epochs
#     ax1.plot(epochs_seen, train_losses, label="Training loss")
#     ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
#     ax1.set_xlabel("Epochs")
#     ax1.set_ylabel("Loss")
#     ax1.legend(loc="upper right")
#     ax1.xaxis.set_major_locator(MaxNLocator(integer=True))  # integer x-axis

#     # Create a second x-axis for tokens seen
#     ax2 = ax1.twiny()  # shares same y-axis
#     ax2.plot(tokens_seen, train_losses, alpha=0)  # invisible plot for alignment
#     ax2.set_xlabel("Tokens seen")

#     fig.tight_layout()
#     plt.savefig("loss-plot.pdf")
#     plt.show()

# # Move epochs tensor to CPU first
# epochs_tensor = torch.linspace(0, epochs, len(train_losses)).cpu()
# plot_losses(epochs_tensor, track_token_seen, train_losses, val_losses)


# #### Load pre-trained weights

# In[44]:


import os
import requests  # Make sure requests is installed
import json
import numpy as np
import tensorflow as tf
from tqdm import tqdm

def download_and_load_gpt2(model_size, models_dir):
    # Validate model size
    allowed_sizes = ("124M", "355M", "774M", "1558M")
    if model_size not in allowed_sizes:
        raise ValueError(f"Model size not in {allowed_sizes}")

    # Define paths
    model_dir = os.path.join(models_dir, model_size)
    base_url = "https://openaipublic.blob.core.windows.net/gpt-2/models"
    filenames = [
        "checkpoint", "encoder.json", "hparams.json",
        "model.ckpt.data-00000-of-00001", "model.ckpt.index",
        "model.ckpt.meta", "vocab.bpe"
    ]

    # Download files
    os.makedirs(model_dir, exist_ok=True)
    for filename in filenames:
        file_url = os.path.join(base_url, model_size, filename)
        file_path = os.path.join(model_dir, filename)
        download_file(file_url, file_path)

    ## We have reached here until now ---> we have downloaded the files on our local machine.

    # Load settings and params
    tf_ckpt_path = tf.train.latest_checkpoint(model_dir)
    settings = json.load(open(os.path.join(model_dir, "hparams.json")))
    params = load_gpt2_params_from_tf_ckpt(tf_ckpt_path, settings)

    return settings, params

def download_file(url, destination):
    try:
        # Send a GET request to download the file, disabling SSL verification
        response = requests.get(url, stream=True, verify=False)

        # Get the total file size from headers, defaulting to 0 if not present
        file_size = int(response.headers.get("content-length", 0))

        # Check if file exists and has the same size
        if os.path.exists(destination):
            file_size_local = os.path.getsize(destination)
            if file_size == file_size_local:
                print(f"File already exists and is up-to-date: {destination}")
                return

        # Define the block size for reading the file
        block_size = 1024  # 1 Kilobyte

        # Initialize the progress bar with total file size
        progress_bar_description = url.split("/")[-1]  # Extract filename from URL
        with tqdm(total=file_size, unit="iB", unit_scale=True, desc=progress_bar_description) as progress_bar:
            # Open the destination file in binary write mode
            with open(destination, "wb") as file:
                # Iterate over the file data in chunks
                for chunk in response.iter_content(block_size):
                    progress_bar.update(len(chunk))  # Update progress bar
                    file.write(chunk)  # Write the chunk to the file

    except requests.exceptions.RequestException as e:
        print(f"Error downloading the file: {e}")
        print(f"Please check the URL: {url}")

def load_gpt2_params_from_tf_ckpt(ckpt_path, settings):
    # Initialize parameters dictionary with empty blocks for each layer
    params = {"blocks": [{} for _ in range(settings["n_layer"])]}

    # Iterate over each variable in the checkpoint
    for name, _ in tf.train.list_variables(ckpt_path):
        # Load the variable and remove singleton dimensions
        variable_array = np.squeeze(tf.train.load_variable(ckpt_path, name))

        # Process the variable name to extract relevant parts
        variable_name_parts = name.split("/")[1:]  # Skip the 'model/' prefix

        # Identify the target dictionary for the variable
        target_dict = params
        if variable_name_parts[0].startswith("h"):
            layer_number = int(variable_name_parts[0][1:])
            target_dict = params["blocks"][layer_number]

        # Recursively access or create nested dictionaries
        for key in variable_name_parts[1:-1]:
            target_dict = target_dict.setdefault(key, {})

        # Assign the variable array to the last key
        last_key = variable_name_parts[-1]
        target_dict[last_key] = variable_array

    return params


# In[45]:


import tensorflow as tf
# from tqdm import tqdm
import tiktoken
tokenizer = tiktoken.get_encoding("gpt2")

# print("TensorFlow version:", tf.__version__)
# print("tqdm version:", tqdm.__version__)
# from gpt_download3 import download_and_load_gpt2
settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")

# Define model configurations in a dictionary for compactness
model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

# Copy the base configuration and update with specific model settings
model_name = "gpt2-small (124M)"  # Example model name
NEW_CONFIG = GPT_CONFIG_124M.copy()
NEW_CONFIG.update(model_configs[model_name])
def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))
import numpy as np

def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params['wpe'])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params['wte'])

    for b in range(len(params["blocks"])):
        q_w, k_w, v_w = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.weight = assign(
            gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        gpt.trf_blocks[b].att.W_key.weight = assign(
            gpt.trf_blocks[b].att.W_key.weight, k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = assign(
            gpt.trf_blocks[b].att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.bias = assign(
            gpt.trf_blocks[b].att.W_query.bias, q_b)
        gpt.trf_blocks[b].att.W_key.bias = assign(
            gpt.trf_blocks[b].att.W_key.bias, k_b)
        gpt.trf_blocks[b].att.W_value.bias = assign(
            gpt.trf_blocks[b].att.W_value.bias, v_b)

        gpt.trf_blocks[b].att.out_proj.weight = assign(
            gpt.trf_blocks[b].att.out_proj.weight, 
            params["blocks"][b]["attn"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].att.out_proj.bias = assign(
            gpt.trf_blocks[b].att.out_proj.bias, 
            params["blocks"][b]["attn"]["c_proj"]["b"])

        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight, 
            params["blocks"][b]["mlp"]["c_fc"]["w"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias, 
            params["blocks"][b]["mlp"]["c_fc"]["b"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight, 
            params["blocks"][b]["mlp"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias, 
            params["blocks"][b]["mlp"]["c_proj"]["b"])

        gpt.trf_blocks[b].norm1.scale = assign(
            gpt.trf_blocks[b].norm1.scale, 
            params["blocks"][b]["ln_1"]["g"])
        gpt.trf_blocks[b].norm1.shift = assign(
            gpt.trf_blocks[b].norm1.shift, 
            params["blocks"][b]["ln_1"]["b"])
        gpt.trf_blocks[b].norm2.scale = assign(
            gpt.trf_blocks[b].norm2.scale, 
            params["blocks"][b]["ln_2"]["g"])
        gpt.trf_blocks[b].norm2.shift = assign(
            gpt.trf_blocks[b].norm2.shift, 
            params["blocks"][b]["ln_2"]["b"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])


NEW_CONFIG.update({"context_length": 1024, "qkv_bias": True})


# In[ ]:


gpt = GPTModel(NEW_CONFIG)
load_weights_into_gpt(gpt, params)

gpt.eval()
token_ids = generate(
    model=gpt,
    idx=text_to_token_ids("Every effort moves you", tokenizer).to(device),
    max_new_tokens=100,
    context_size=NEW_CONFIG["context_length"],
    tok_k=2,
    temperature=0.2,
    device=device
)

print("Output text:\n", token_ids_to_text(token_ids, tokenizer))


# In[47]:


save_model_weights(gpt)


# In[48]:


import tiktoken
tokenizer = tiktoken.get_encoding("gpt2")
torch.manual_seed(123)
NEW_CONFIG=GPT_CONFIG_124M.copy()
NEW_CONFIG.update({"context_length": 1024, "qkv_bias": True})
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpt = GPTModel(NEW_CONFIG)
gpt.to(device)
load_model_weights(gpt)
gpt.eval()
token_ids = generate(
    model=gpt,
    idx=text_to_token_ids("Every effort moves you", tokenizer).to(device),
    max_new_tokens=100,
    context_size=NEW_CONFIG["context_length"],
    tok_k=50,
    temperature=0.2,
    device=device
)

print("Output text:\n", token_ids_to_text(token_ids, tokenizer))


# In[ ]:




