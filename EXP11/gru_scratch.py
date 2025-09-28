import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.nn import functional as F
class GRUScratch(nn.Module):
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super(GRUScratch, self).__init__()
        self.num_hiddens = num_hiddens
        # Initialize weights and biases for the GRU layers
        def init_weight(shape):
            return nn.Parameter(torch.randn(shape) * sigma)
        self.W_xz, self.W_hz, self.b_z = (init_weight((num_inputs, num_hiddens)),
                                          init_weight((num_hiddens, num_hiddens)),
                                          nn.Parameter(torch.zeros(num_hiddens)))
        self.W_xr, self.W_hr, self.b_r = (init_weight((num_inputs, num_hiddens)),
                                          init_weight((num_hiddens, num_hiddens)),
                                          nn.Parameter(torch.zeros(num_hiddens)))
        self.W_xh, self.W_hh, self.b_h = (init_weight((num_inputs, num_hiddens)),
                                          init_weight((num_hiddens, num_hiddens)),
                                          nn.Parameter(torch.zeros(num_hiddens)))
    
    def forward(self, inputs, H=None):
        if H is None:
            # Initial state with shape: (batch_size, num_hiddens)
            H = torch.zeros((inputs.shape[1], self.num_hiddens), device=inputs.device)
        outputs = []
        for X in inputs:
            Z = torch.sigmoid(torch.matmul(X, self.W_xz) + torch.matmul(H, self.W_hz) + self.b_z)
            R = torch.sigmoid(torch.matmul(X, self.W_xr) + torch.matmul(H, self.W_hr) + self.b_r)
            H_tilde = torch.tanh(torch.matmul(X, self.W_xh) + R * (torch.matmul(H, self.W_hh)) + self.b_h)
            H = Z * H + (1 - Z) * H_tilde
            outputs.append(H.unsqueeze(0))
        return torch.cat(outputs, dim=0), H
# Test the GRU implementation
if __name__ == "__main__":
    print("Testing GRU from Scratch Implementation")
    print("=" * 50)
    
    # Create a simple test case
    batch_size = 2
    sequence_length = 5
    num_inputs = 4
    num_hiddens = 6
    
    # Initialize GRU
    gru = GRUScratch(num_inputs=num_inputs, num_hiddens=num_hiddens)
    print(f"Created GRU with:")
    print(f"  - Input size: {num_inputs}")
    print(f"  - Hidden size: {num_hiddens}")
    print(f"  - Parameters: {sum(p.numel() for p in gru.parameters())}")
    
    # Create random input data
    # Shape: (sequence_length, batch_size, num_inputs)
    inputs = torch.randn(sequence_length, batch_size, num_inputs)
    print(f"\nInput shape: {inputs.shape}")
    print(f"Sample input (first timestep):\n{inputs[0]}")
    
    # Forward pass
    outputs, final_hidden = gru(inputs)
    print(f"\nOutput shape: {outputs.shape}")
    print(f"Final hidden state shape: {final_hidden.shape}")
    print(f"Final hidden state:\n{final_hidden}")
    
    print("\n" + "=" * 50)
    print("GRU implementation working successfully! ✓")

# Commented out training code for reference:
# data = d21.TimeMachineDataModule(batch_size=1024, num_steps=32)
# gru = GRUScratch(num_inputs=len(data.vocab), num_hiddens=32)
# model = d21.RNNLM(gru, vocab_size=len(data.vocab), lr=4)
# trainer = pl.Trainer(max_epochs=50, gradient_clip_val=1, num_gpus=1)
# trainer.fit(model, datamodule=data)