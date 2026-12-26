import torch
import random
import os

from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter

from model import RNN
from data import trial_generator

print("CUDA AVAILABLE: ", torch.cuda.is_available())
device = 'cuda' if torch.cuda.is_available() else 'cpu'

try:
    os.mkdir("ckpt")
except FileExistsError:
    print("DIRECTORY ckpt EXISTS")

LR = 1e-4
T = 750
SIGMA_IN = 0.1
n_steps = 625
CLIP_VALUE = 0.1
BATCH = 256

comment = f"{LR}_{n_steps}_{BATCH}_{CLIP_VALUE}"

# $ tensorboard --logdir=runs
writer = SummaryWriter(comment=comment)

def evaluate(u, target, d_m, d_c, is_color, model, loss_fn, step):
    test_loss, correct = 0, 0

    with torch.no_grad():
        z, _, _ = model(u)
        
        z0 = z[:, 0, 0]
        zT = z[:, -1, 0]

        outputs = torch.stack([z0, zT], dim=1)
        targets = torch.stack([torch.zeros_like(target), target], dim=1)

        test_loss = loss_fn(outputs, targets)
        
        pred = torch.sign(z[:, -1, 0])
        correct = (pred == target)
        
        accuracy = correct.float().mean().item() * 100
        avg_test_loss = test_loss.item()

        ## ADD context, conflict trials, conflict in each context

        conflict_trial            = torch.sign(d_m) != torch.sign(d_c)
        conflict_acc              = correct[conflict_trial].float().mean().item() * 100
        no_conflict_acc           = correct[~conflict_trial].float().mean().item() * 100
        is_color_acc              = correct[is_color].float().mean().item() * 100
        is_not_color_acc          = correct[~is_color].float().mean().item() * 100
        conflict_color_acc        = correct[conflict_trial & is_color].float().mean().item() * 100
        conflict_not_color_acc    = correct[conflict_trial & ~is_color].float().mean().item() * 100
        no_conflict_color_acc     = correct[~conflict_trial & is_color].float().mean().item() * 100
        no_conflict_not_color_acc = correct[~conflict_trial & ~is_color].float().mean().item() * 100

        writer.add_scalar("Loss/test", avg_test_loss, step)
        writer.add_scalar("Conflict Accuracy", conflict_acc, step)
        writer.add_scalar("No Conflict Accuracy", no_conflict_acc, step)
        writer.add_scalar("Color Accuracy", is_color_acc, step)
        writer.add_scalar("Non-color Accuracy", is_not_color_acc, step)
        writer.add_scalar("Conflict & Color Accuracy", conflict_color_acc, step)
        writer.add_scalar("Conflict & Non-Color Accuracy", conflict_not_color_acc, step)
        writer.add_scalar("No Conflict & Color Accuracy", no_conflict_color_acc, step)
        writer.add_scalar("No Conflict & Non-Color Accuracy", no_conflict_not_color_acc, step)

        metrics = {"acc": accuracy, 
                   "loss": avg_test_loss,
                   "conflict_acc": conflict_acc,
                   "no_conflict_acc": no_conflict_acc, 
                   "is_color_acc": is_color_acc, 
                   "is_not_color_acc": is_not_color_acc,
                   "conflict_color_acc": conflict_color_acc,
                   "conflict_not_color_acc": conflict_not_color_acc,
                   "no_conflict_color_acc": no_conflict_color_acc,
                   "no_conflict_not_color_acc": no_conflict_not_color_acc,
                   }

        return metrics

def training_loop(target, model, loss_fn, optimizer, n_steps, sigma_in, batch):
    for step in range(n_steps):
        u, target, d_m, d_c, is_color = trial_generator(T, sigma_in, batch, device)
        z, _, _ = model(u)      # (batch, T, 1)

        z0 = z[:, 0, 0]   # (batch,)
        zT = z[:, -1, 0]  # (batch,)

        outputs = torch.stack([z0, zT], dim=1)                              # (batch, 2)
        targets = torch.stack([torch.zeros_like(target), target], dim=1)    # (batch, 2)

        loss = nn.MSELoss()(outputs, targets)

        loss.backward()

        nn.utils.clip_grad_value_(model.parameters(), clip_value=CLIP_VALUE)

        optimizer.step()
        optimizer.zero_grad()

        hist.append(loss.item())

        metrics = evaluate(u_val, target_val, dm_val, dc_val, is_color_val, model, loss_fn, step)

        writer.add_scalar("Loss/train", loss, step)

        best_val = float("inf")

        if step % 25 == 0:
            print((f"STEP: {step} || LOSS: {loss.item():.4f}"))

            ## Save model
            if metrics["loss"] < best_val:
                best_val = metrics["loss"]
                torch.save({
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": loss
                }, f"ckpt/best.pt")
        
        if (step-1) % 100 == 0 & step > 50:
                print(f"VAL ACC: {metrics["acc"]:.4f} | VAL LOSS: {metrics["loss"]:.4f}")



model = RNN(n_in=4, n_hid=100, dt=0.001, tau=0.01, sigma_x=0.1).to(device)
torch.manual_seed(42)
u_val, target_val, dm_val, dc_val, is_color_val = trial_generator(T, SIGMA_IN, 2000, device)

## Loss function & Optimizer

loss_fn = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=LR)

print("Model's state_dict:")
for param_tensor in model.state_dict():
    print(param_tensor, "\t", model.state_dict()[param_tensor].size())

print("Optimizer's state_dict:")
for var_name in optimizer.state_dict():
    print(var_name, "\t", optimizer.state_dict()[var_name])

input, target, _, _, _ = trial_generator(T, SIGMA_IN, BATCH, device)
# print(input, target)
z, _, _ = model(input)
# print(z.shape)

## Training Loop
hist = []
training_loop(target, model, loss_fn, optimizer, n_steps, SIGMA_IN, batch=BATCH)

writer.flush()
writer.close()