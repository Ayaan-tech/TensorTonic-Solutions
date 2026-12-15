import torch

def train_tiny_micrograd_mlp(inputs: torch.Tensor, targets: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], learning_rate: float, steps: int) -> tuple:
    """
    Returns final predictions, final loss, trained weights, trained biases, and pre-update loss history.
    """
    trained_weights = [weight.clone() for weight in weights]
    trained_biases = [bias.clone() for bias in biases]
    def forward():
        activations = [inputs]
        current = inputs
        for weight, bias in zip(trained_weights, trained_biases):
            current = torch.tanh(current@weight.T + bias)
            activations.append(current)
        predictions  = current[:,0]
        loss = ((predictions - targets)**2).sum()
        return predictions, loss, activations
    loss_history = []
    for _ in range(steps):
        predictions, loss, activations = forward()
        loss_history.append(loss.clone())
        delta = (2*(predictions - targets)).unsqueeze(1)
        weight_gradients  = [None] * len(trained_weights)
        bias_gradients = [None] * len(trained_biases)
        for layer_index in range(len(trained_weights)-1 , -1 , -1):
            activation = activations[layer_index+1]
            delta = delta * (1-activation**2)
            previous_activation = activations[layer_index]
            weight_gradients[layer_index] = delta.T @ previous_activation
            bias_gradients[layer_index] = delta.sum(dim=0)
            if layer_index > 0:
                delta = delta @ trained_weights[layer_index]
        trained_biases = [
            bias - learning_rate*gradient
            for bias, gradient in zip(trained_biases, bias_gradients)
        ]
        trained_weights = [
            weight - learning_rate*gradient
            for weight, gradient in zip(trained_weights, weight_gradients)
        ]
    predictions, final_loss, _ = forward()
    return (
        predictions,
        final_loss,
        trained_weights,
        trained_biases,
        loss_history
    )