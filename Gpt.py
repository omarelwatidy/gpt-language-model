import torch                                 # Import PyTorch library
import torch.nn as nn                        # Import neural network module
from torch.nn import functional as F         # Import functional API for layers/activations

batch_size = 64                              # Number of sequences processed in parallel
block_size = 256                             # Maximum context length for predictions
max_iters = 5000                             # Total training iterations
eval_interval = 500                          # Interval for evaluating model performance
learning_rate = 3e-4                         # Learning rate for optimizer
device = 'cuda' if torch.cuda.is_available() else 'cpu'  # Use GPU if available, else CPU
eval_iters = 200                             # Number of evaluation iterations
n_embd = 384                                 # Embedding dimension size
n_head = 6                                   # Number of attention heads
n_layer = 6                                  # Number of Transformer layers
dropout = 0.2                                # Dropout probability

torch.manual_seed(1337)                      # Set random seed for reproducibility

!wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt  # Download dataset

with open('input.txt', 'r', encoding='utf-8') as f:  
    text = f.read()                          # Read dataset into a string

chars = sorted(list(set(text)))              # Get all unique characters
vocab_size = len(chars)                      # Vocabulary size
stoi = { ch:i for i,ch in enumerate(chars) } # Character to index mapping
itos = { i:ch for i,ch in enumerate(chars) } # Index to character mapping
encode = lambda s: [stoi[c] for c in s]      # Convert string to list of integers
decode = lambda l: ''.join([itos[i] for i in l])  # Convert list of integers back to string

data = torch.tensor(encode(text), dtype=torch.long)  # Encode entire dataset
n = int(0.9*len(data))                     # 90% training split, 10% validation
train_data = data[:n]                      # Training data
val_data = data[n:]                        # Validation data

def get_batch(split):                        # Function to sample a batch of training/validation data
    data = train_data if split == 'train' else val_data  
    ix = torch.randint(len(data) - block_size, (batch_size,))  
    x = torch.stack([data[i:i+block_size] for i in ix])  
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])  
    x, y = x.to(device), y.to(device)  
    return x, y

@torch.no_grad()                             # Disable gradient computation (faster evaluation)
def estimate_loss():                         # Function to estimate average loss on train and validation sets
    out = {}
    model.eval()                             # Put model in evaluation mode
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()           # Store average loss
    model.train()                            # Back to training mode
    return out

class Head(nn.Module):                       # Defines one head of self-attention
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)   # Linear layer for keys
        self.query = nn.Linear(n_embd, head_size, bias=False) # Linear layer for queries
        self.value = nn.Linear(n_embd, head_size, bias=False) # Linear layer for values
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))  # Mask to prevent future info
        self.dropout = nn.Dropout(dropout)   # Dropout regularization

    def forward(self, x):
        B,T,C = x.shape                      # Batch, time, channels
        k = self.key(x)                      # Compute keys
        q = self.query(x)                    # Compute queries
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5   # Scaled dot-product attention
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # Apply causal mask
        wei = F.softmax(wei, dim=-1)         # Normalize with softmax
        wei = self.dropout(wei)              # Apply dropout
        v = self.value(x)                    # Compute values
        out = wei @ v                        # Weighted sum of values
        return out

class MultiHeadAttention(nn.Module):         # Multi-head attention mechanism
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])  
        self.proj = nn.Linear(head_size * num_heads, n_embd)  # Projection layer
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)   # Concatenate outputs of all heads
        out = self.dropout(self.proj(out))                    # Project back to embedding size
        return out

class FeedFoward(nn.Module):                  # Feed-forward network
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # Expand dimension
            nn.ReLU(),                       # Apply non-linearity
            nn.Linear(4 * n_embd, n_embd),   # Project back
            nn.Dropout(dropout),             # Apply dropout
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):                       # Transformer block (attention + feedforward)
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)  # Multi-head self-attention
        self.ffwd = FeedFoward(n_embd)                   # Feedforward network
        self.ln1 = nn.LayerNorm(n_embd)                  # Layer normalization 1
        self.ln2 = nn.LayerNorm(n_embd)                  # Layer normalization 2

    def forward(self, x):
        x = x + self.sa(self.ln1(x))                     # Residual connection (attention)
        x = x + self.ffwd(self.ln2(x))                   # Residual connection (feedforward)
        return x

class GPTLanguageModel(nn.Module):            # GPT language model
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)   # Token embeddings
        self.position_embedding_table = nn.Embedding(block_size, n_embd) # Positional embeddings
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])  
        self.ln_f = nn.LayerNorm(n_embd)      # Final layer normalization
        self.lm_head = nn.Linear(n_embd, vocab_size)     # Output layer
        self.apply(self._init_weights)        # Apply weight initialization

    def _init_weights(self, module):          # Initialize weights
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):     # Forward pass
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)        # Token embeddings
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # Positional embeddings
        x = tok_emb + pos_emb                            # Combine embeddings
        x = self.blocks(x)                               # Pass through Transformer blocks
        x = self.ln_f(x)                                 # Apply final normalization
        logits = self.lm_head(x)                         # Predict logits for next token
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)                 # Reshape for loss computation
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)      # Compute cross-entropy loss
        return logits, loss

    def generate(self, idx, max_new_tokens):  # Generate new tokens autoregressively
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]               # Keep only last context window
            logits, loss = self(idx_cond)                 
            logits = logits[:, -1, :]                     # Focus on last time step
            probs = F.softmax(logits, dim=-1)             # Convert to probabilities
            idx_next = torch.multinomial(probs, num_samples=1)  # Sample next token
            idx = torch.cat((idx, idx_next), dim=1)       # Append to sequence
        return idx

model = GPTLanguageModel()                   # Initialize model
m = model.to(device)                         # Move model to GPU/CPU
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')  # Print number of parameters

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)  # AdamW optimizer

for iter in range(max_iters):                # Training loop
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()             # Evaluate loss periodically
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    xb, yb = get_batch('train')              # Get training batch
    logits, loss = model(xb, yb)             # Forward pass
    optimizer.zero_grad(set_to_none=True)    # Reset gradients
    loss.backward()                          # Backpropagation
    optimizer.step()                         # Update weights

context = torch.zeros((1, 1), dtype=torch.long, device=device)   # Starting token
print(decode(m.generate(context, max_new_tokens=500)[0].tolist())) # Generate sample text
