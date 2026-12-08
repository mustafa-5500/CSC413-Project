from transformers import AutoModelForSequenceClassification


def build_model(name: str, num_labels: int = 2):
    """
    Load given model from pretrained transformers
    """
    return AutoModelForSequenceClassification.from_pretrained(name, num_labels=num_labels)


def count_parameters(model) -> int:
    """
    Return model parameter count
    """
    return sum(p.numel() for p in model.parameters())
