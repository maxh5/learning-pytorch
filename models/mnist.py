import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter

class Network(nn.Module):
    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

def main():
    # HYPERPARAMETERS:
    learning_rate = 0.1
    batch_size = 64
    max_epochs = 100
    patience = 3 # early stop
    weight_decay = 1e-4

    # EXPERIMENT INFO:
    architecture = "mlp-784-64-10"
    optimizer_name = "SGD"
    run_name = (
        f"mnist_arch={architecture}_lr={learning_rate}_batch={batch_size}_"
        f"opt={optimizer_name}_wd={weight_decay}"
    )

    # LOAD DATASET
    train_loader, val_loader, test_loader = load_dataset(batch_size)

    # INITIALIZE MODEL
    device = "cpu"
    model = Network().to(device)
    writer = SummaryWriter(f"runs/{run_name}")

    sample_images, _ = next(iter(train_loader))
    writer.add_graph(model, sample_images.to(device))

    print(model.parameters())

    # LOSS FUNCTION + OPTIMIZER
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # EARLY STOPPING VARIABLES
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    # TRAINING LOOP
    for i in range(max_epochs):
        epoch = i + 1

        print(f"\nEpoch {epoch}\n-------------------------")
        train_loss, train_accuracy = train(train_loader, model, loss_fn, optimizer, device)
        val_loss, val_accuracy = evaluate(val_loader, model, loss_fn, device)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/validation", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_accuracy, epoch)
        writer.add_scalar("Accuracy/validation", val_accuracy, epoch)

        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {100 * train_accuracy:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {100 * val_accuracy:.2f}%")

        # CHECK FOR IMPROVEMENT
        if val_loss < best_val_loss:
            print("Validation improved. Saving model.")

            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                "best_model.pth"
            )
        
        else:
            epochs_without_improvement += 1
            print(f"No improvement for {epochs_without_improvement} epoch(s).")

        # EARLY STOPPING
        if epochs_without_improvement == patience:
                   print("\nEarly stopping triggered.")
                   break

    # LOAD BEST MODEL
    model.load_state_dict(
        torch.load("best_model.pth")
    )

    print("\nFinal Test Performance")
    print("-------------------------")

    test_loss, test_accuracy = evaluate(test_loader, model, loss_fn, device)

    writer.add_scalar("Loss/test", test_loss)
    writer.add_scalar("Accuracy/test", test_accuracy)
    writer.add_hparams(
        {
            "architecture": architecture,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "optimizer": optimizer_name,
            "weight_decay": weight_decay,
        },
        {
            "best_val_loss": best_val_loss,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
        }
    )
    writer.close()

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {100 * test_accuracy:.2f}%")

    print("Done!")
    

def train(dataloader, model, loss_fn, optimizer, device):
    model.train();

    size = len(dataloader.dataset)
    total_loss = 0
    correct = 0

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Forward pass
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()

        if batch % 100 == 0:
            print(f"loss: {loss.item():>7f}")

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / size

    return avg_loss, accuracy

def evaluate(dataloader, model, loss_fn, device):
    model.eval()

    size = len(dataloader.dataset)
    total_loss = 0
    correct = 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)

            pred = model(X)

            total_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / size

    return avg_loss, accuracy


def load_dataset(batch_size):
    transform = transforms.ToTensor()

    full_train_dataset = datasets.MNIST(
        root = "./data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root = "./data",
        train=False,
        download=True,
        transform=transform
    )

    #  SPLIT INTO TRAIN & VALIDAION

    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    main()