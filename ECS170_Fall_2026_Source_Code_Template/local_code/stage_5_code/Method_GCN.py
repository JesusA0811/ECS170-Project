from local_code.base_class.method import method
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
import csv

class Method_GCN(method, nn.Module):

    max_epoch = 200
    learning_rate = 0.01
    hidden_dim = 16
    dropout_rate = 0.5

    def __init__(self, mName, mDescription, input_dim, num_classes):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)

        self.input_dim = input_dim
        self.num_classes = num_classes

        torch.manual_seed(43)

        self.gc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.gc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.gc3 = nn.Linear(self.hidden_dim, self.num_classes)


        self.device = torch.device("cpu")
        self.to(self.device)

        self.loss_history = []
        self.accuracy_history = []

        print("Using device:", self.device)

    def forward(self, X, A):
        # First graph convolution layer
        H = torch.mm(A, X)
        H = self.gc1(H)
        H = F.relu(H)

        # Dropout
        H = F.dropout(H, p=self.dropout_rate, training=self.training)

        # Second graph convolution layer
        H = torch.mm(A, H)
        H = self.gc2(H)
        H = F.relu(H)

        # Dropout
        H = F.dropout(H, p=self.dropout_rate, training=self.training)

        # Third graph convolution layer
        H = torch.mm(A, H)
        output = self.gc3(H)

        return output

    def fit(self, X, A, y, idx_train, idx_val):

        optimizer = torch.optim.Adam(
            [
                {'params': self.gc1.parameters(), 'weight_decay': 5e-4},
                {'params': self.gc2.parameters(), 'weight_decay': 0.0},
                {'params': self.gc3.parameters(), 'weight_decay': 0.0}
            ],
            lr=self.learning_rate
        )

        loss_function = nn.CrossEntropyLoss()

        X = X.to(self.device)
        A = A.to(self.device)
        y = y.to(self.device)
        idx_train = idx_train.to(self.device)
        idx_val = idx_val.to(self.device)

        best_val_loss = float('inf')
        patience = 10
        patience_counter = 0
        best_model_state = None

        for epoch in range(self.max_epoch):

            self.train()
            optimizer.zero_grad()

            output = self.forward(X, A)

            loss = loss_function(
                output[idx_train],
                y[idx_train]
            )

            loss.backward()
            optimizer.step()

            # Calculate Validation Loss
            self.eval()

            with torch.no_grad():
                val_output = self.forward(X, A)
                val_loss = loss_function(
                    val_output[idx_val],
                    y[idx_val]
                ).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                best_model_state = {
                    key: value.detach().clone()
                    for key, value in self.state_dict().items()
                }
            else:
                patience_counter += 1

            # Track Training Accuracy
            predictions = output[idx_train].argmax(dim=1)
            accuracy = (predictions == y[idx_train]).float().mean().item()

            self.loss_history.append(loss.item())
            self.accuracy_history.append(accuracy)

            print(
                f"Epoch: {epoch+1}/{self.max_epoch}, "
                f"| Loss: {loss.item():.4f}, "
                f"| Accuracy: {accuracy:.4f}"
            )

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break


        # Restore the model with the lowest validation loss
        if best_model_state is not None:
            self.load_state_dict(best_model_state)

    def test(self, X, A, y, idx_test):
        self.eval()

        X = X.to(self.device)
        A = A.to(self.device)
        y = y.to(self.device)
        idx_test = idx_test.to(self.device)

        with torch.no_grad():
            output = self.forward(X, A)

            predictions = output[idx_test].argmax(dim=1)

            # Convert tensors to NumPy arrays
            true_labels = y[idx_test].cpu().numpy()
            predicted_labels = predictions.cpu().numpy()

            # Calculate evaluation metrics
            accuracy = accuracy_score(true_labels, predicted_labels)
            precision = precision_score(
                true_labels, predicted_labels, average='macro', zero_division=0
            )
            recall = recall_score(
                true_labels, predicted_labels, average='macro', zero_division=0
            )
            f1 = f1_score(
                true_labels, predicted_labels, average='macro', zero_division=0
            )

        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }

        print("\nTest Results")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")

        return results

    def plot_learning_curves(self, dataset_name):
        # Create results directory
        results_dir = os.path.join('results', 'stage_5', '3_layer_GCN', dataset_name)
        os.makedirs(results_dir, exist_ok=True)

        epochs = range(1, len(self.loss_history) + 1)

        # Plot training loss
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, self.loss_history, label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{dataset_name.upper()} Training Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(results_dir, f'{dataset_name}_loss.png'))
        plt.show()
        plt.close()

        # Plot training accuracy
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, self.accuracy_history, label='Training Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title(f'{dataset_name.upper()} Training Accuracy')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(results_dir, f'{dataset_name}_accuracy.png'))
        plt.show()
        plt.close()

    def run(self):

        graph = self.data['graph']
        splits = self.data['train_test_val']

        X = graph['X']
        A = graph['utility']['A']
        y = graph['y']

        idx_train = splits['idx_train']
        idx_val = splits['idx_val']
        idx_test = splits['idx_test']

        # Train the GCN
        self.fit(X, A, y, idx_train, idx_val)

        # Evaluate the GCN
        test_results = self.test(X, A, y, idx_test)

        #Save evaluation metrics
        results_dir = os.path.join('results', 'stage_5', '3_layer_GCN', self.dataset_name)
        os.makedirs(results_dir, exist_ok=True)

        results_file = os.path.join(results_dir, 'evaluation_metrics.csv')

        with open(results_file, 'w', newline='') as file:
            writer = csv.writer(file)

            writer.writerow(['Metric', 'Score'])
            for metric, score in test_results.items():
                writer.writerow([metric, score])

        # Save model configuration
        config_file = os.path.join(results_dir, 'model_config.csv')

        with open(config_file, 'w', newline='') as file:
            writer = csv.writer(file)

            writer.writerow(['Parameter', 'Value'])
            writer.writerow(['Model', '3-Layer GCN'])
            writer.writerow(['Input Dimension', self.input_dim])
            writer.writerow(['Hidden Dimension', self.hidden_dim])
            writer.writerow(['Output Dimension', self.num_classes])
            writer.writerow(['Epochs', self.max_epoch])
            writer.writerow(['Learning Rate', self.learning_rate])
            writer.writerow(['Dropout Rate', self.dropout_rate])
            writer.writerow(['Weight Decay', 5e-4])
            writer.writerow(['Optimizer', 'Adam'])
            writer.writerow(['Loss Function', 'Cross Entropy'])
            writer.writerow(['Activation Function', 'ReLU'])
            writer.writerow(['Device', str(self.device)])
            writer.writerow(['Random Seed', 43])

        # Save training history
        history_file = os.path.join(results_dir, 'training_history.csv')

        with open(history_file, 'w', newline='') as file:
            writer = csv.writer(file)

            writer.writerow(['Epoch', 'Training Loss', 'Training Accuracy'])

            for epoch in range(len(self.loss_history)):
                writer.writerow([
                    epoch + 1,
                    self.loss_history[epoch],
                    self.accuracy_history[epoch]
                ])

        #Generate learning curves
        self.plot_learning_curves(self.dataset_name)

        return test_results




