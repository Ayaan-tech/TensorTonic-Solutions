import torch

def sgd_training_step(inputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, learning_rate: float) -> tuple:
    """
    Returns old loss, new loss, updated weights, updated bias, weight gradients, and bias gradient.
    """
    old_predictions = torch.tanh(inputs @ weights + bias)
    old_loss = ((old_predictions - targets)**2).sum()
    delta = (
        2*(old_predictions - targets)*(1-old_predictions**2)
    )
    weight_gradient = inputs.T @ delta
    bias_gradient = delta.sum()
    updated_weights = weights - learning_rate*weight_gradient
    updated_bias = bias - learning_rate*bias_gradient
    new_predictions = torch.tanh(inputs @ updated_weights + updated_bias)
    new_loss = ((new_predictions - targets)**2).sum()
    return (
        old_loss,
        new_loss,
        updated_weights,
        updated_bias,
        weight_gradient,
        bias_gradient
    )
