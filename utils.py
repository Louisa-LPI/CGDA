import numpy as np
import random
import torch
from sklearn.metrics import f1_score
import torch.nn.functional as F

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def predict(y_pred, y_true):
    top_k_list = y_true.sum(1).int()
    predictions = []
    for i in range(y_true.shape[0]):
        pred_i = torch.zeros(y_true.shape[1], device=y_true.device)
        pred_i[(torch.sort(y_pred[i, :]).indices)[-top_k_list[i]:]] = 1 # highest pred prob -> 1
        predictions.append(torch.reshape(pred_i, (1, -1)))
    predictions = torch.cat(predictions, 0)
    return predictions.cpu().numpy()

def f1_scores(y_pred, y_true):
    results = {}
    predictions = predict(y_pred, y_true)
    averages = ["micro", "macro"]
    for average in averages:
        results[average] = f1_score(y_true.cpu().numpy(), predictions, average=average)
    return results["micro"], results["macro"]

def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)

# def irm_penalty(logits, y, loss_func):
#     dummy_scale = torch.tensor(1.0, requires_grad=True, device=logits.device)
#     loss = loss_func(logits * dummy_scale, y)
#     grad = torch.autograd.grad(loss, [dummy_scale], create_graph=True)[0]
#     return torch.sum(grad ** 2)

def irm_penalty(logits, y, loss_func=None):
    """
    Closed-form IRM gradient penalty, exact for nn.CrossEntropyLoss(logits, target).
    Derivation:
        R(w) = CE(w * logits, y)
        dR/dw |_{w=1} = <logits, softmax(logits) - y_target>
        penalty       = (mean_i dR_i/dw)^2
    Avoids second-order autograd entirely.
    """
    probs = F.softmax(logits, dim=1)

    if y.dtype == torch.long:
        y_target = F.one_hot(y, num_classes=logits.size(1)).to(logits.dtype)
    else:
        y_target = y.to(logits.dtype)

    per_sample_grad = (logits * (probs - y_target)).sum(dim=1)   # [N]
    grad = per_sample_grad.mean()                               # scalar
    return grad ** 2