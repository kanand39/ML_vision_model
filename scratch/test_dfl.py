"""
Unit test and numerical verification for Distribution Focal Loss (DFL).
Tests:
1. DFL Projection / Integral forward pass
2. DFL Loss computation with clamped target values
3. Gradient propagation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DFL(nn.Module):
    """
    Distribution Focal Loss (DFL) integral and loss module.
    Proposed in Generalized Focal Loss (Li et al., NeurIPS 2020).
    """
    def __init__(self, reg_max: int = 16):
        super().__init__()
        self.reg_max = reg_max
        self.register_buffer(
            'project',
            torch.arange(reg_max, dtype=torch.float32).view(1, 1, reg_max, 1, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert (B, 4 * reg_max, H, W) discrete logits to (B, 4, H, W) continuous distance.
        """
        b, _, h, w = x.shape
        # Reshape to (B, 4, reg_max, H, W)
        x = x.view(b, 4, self.reg_max, h, w)
        prob = F.softmax(x, dim=2)
        # Integral expectation: sum(P_i * i)
        dist = (prob * self.project).sum(dim=2)  # (B, 4, H, W)
        return dist
        
    def loss(self, pred_logits: torch.Tensor, target_dist: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
        """
        Compute DFL loss.
        Args:
            pred_logits: (N, 4, reg_max) or (N, 4 * reg_max) raw distribution logits
            target_dist: (N, 4) target continuous distance in grid-cell units
            weights: (N,) or (N, 4) optional sample weights
        """
        if pred_logits.ndim == 2:
            pred_logits = pred_logits.view(-1, 4, self.reg_max)
            
        target = target_dist.clamp(0, self.reg_max - 1.01)
        target_left = target.long()
        target_right = target_left + 1
        
        weight_left = target_right.float() - target
        weight_right = target - target_left.float()
        
        # log_softmax over the reg_max distribution
        log_prob = F.log_softmax(pred_logits, dim=-1) # (N, 4, reg_max)
        
        loss_left = -log_prob.gather(-1, target_left.unsqueeze(-1)).squeeze(-1) * weight_left
        loss_right = -log_prob.gather(-1, target_right.unsqueeze(-1)).squeeze(-1) * weight_right
        
        dfl_loss = (loss_left + loss_right).sum(dim=-1) # (N,) sum over 4 coords
        
        if weights is not None:
            return (dfl_loss * weights).sum() / weights.sum().clamp(min=1e-4)
        return dfl_loss.mean()

def main():
    print("Testing DFL implementation...")
    dfl = DFL(reg_max=16)
    
    # Test forward integral
    dummy_input = torch.randn(2, 64, 36, 36, requires_grad=True)
    continuous_dist = dfl(dummy_input)
    print(f"Input shape: {dummy_input.shape} -> Output continuous dist shape: {continuous_dist.shape}")
    assert continuous_dist.shape == (2, 4, 36, 36)
    assert (continuous_dist >= 0).all() and (continuous_dist <= 15).all()
    print("✓ Forward integral projection verified: values in [0, 15]")
    
    # Test loss computation
    pred_logits = dummy_input.permute(0, 2, 3, 1).reshape(-1, 64)
    target_dist = torch.tensor([[2.3, 5.7, 1.2, 8.4]] * pred_logits.shape[0])
    weights = torch.ones(pred_logits.shape[0])
    
    loss = dfl.loss(pred_logits, target_dist, weights)
    print(f"Computed DFL loss: {loss.item():.4f}")
    assert loss.item() > 0
    
    loss.backward()
    assert dummy_input.grad is not None
    print(f"✓ Backward pass verified: gradient norm = {dummy_input.grad.norm().item():.4f}")
    print("All DFL unit tests passed successfully!")

if __name__ == '__main__':
    main()
