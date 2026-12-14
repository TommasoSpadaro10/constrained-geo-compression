import csv
import os
import struct
import numpy as np
import torch
import torch.nn as nn

FEATURES = [
    'volatile acidity', 'citric acid', 'residual sugar',
    'chlorides', 'free sulfur dioxide', 'pH', 'sulphates', 'alcohol',
    'acidity_ratio', 'sulfur_ratio', 'alcohol_density', 'total_acidity'
]
NUM_CLASSES = 10

# Must match nn::Activation enum in include/neuron.hpp
ACT_LEAKY_RELU = 2
ACT_SOFTMAX = 6


class WineQualityClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(len(FEATURES), 88),
            nn.BatchNorm1d(88),
            nn.LeakyReLU(0.01),
            nn.Dropout(p=0.20),
            nn.Linear(88, 10),
            nn.BatchNorm1d(10),
            nn.LeakyReLU(0.01),
            nn.Dropout(p=0.0),
            nn.Linear(10, NUM_CLASSES),
            nn.Softmax(dim=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def fold_linear_bn(linear: nn.Linear, bn: nn.BatchNorm1d):
    """Algebraically fold BatchNorm1d into preceding Linear layer for zero-overhead inference."""
    W = linear.weight.detach().double()
    b = linear.bias.detach().double() if linear.bias is not None else torch.zeros(W.shape[0], dtype=torch.float64)
    gamma = bn.weight.detach().double()
    beta = bn.bias.detach().double()
    mean = bn.running_mean.detach().double()
    var = bn.running_var.detach().double()
    eps = bn.eps

    scale = gamma / torch.sqrt(var + eps)
    W_folded = W * scale.unsqueeze(1)
    b_folded = scale * (b - mean) + beta
    return W_folded.float().numpy(), b_folded.float().numpy()


def export_nnbw(layers_spec, out_path: str):
    """Export dense MLP layers to NNBW binary format loaded by nn::NeuralNetwork::load_nnbw."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as f:
        # Header: Magic "NNBW" (0x4E4E4257), version=1, num_layers, reserved=0
        f.write(struct.pack('<4I', 0x4E4E4257, 1, len(layers_spec), 0))
        for (W, b, act_id, alpha) in layers_spec:
            W = np.ascontiguousarray(W, dtype=np.float32)
            b = np.ascontiguousarray(b, dtype=np.float32)
            out_f, in_f = W.shape
            alpha_bits = struct.unpack('<I', struct.pack('<f', float(alpha)))[0]
            f.write(struct.pack('<7I', 0, in_f, out_f, act_id, alpha_bits, W.nbytes, b.nbytes))
            W.tofile(f)
            b.tofile(f)


def load_wine_test_csv(csv_path: str):
    X_rows, y_rows = [], []
    with open(csv_path, 'r', newline='') as f:
        reader = csv.DictReader(f, delimiter=';')
        for row in reader:
            X_rows.append([float(row[col]) for col in FEATURES])
            y_rows.append(int(float(row['quality'])))
    return np.asarray(X_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int32)


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assets_dir = os.path.join(base_dir, 'benchmarks', '04_wine_inference', 'assets')
    csv_path = os.path.join(assets_dir, 'data', 'winequality-red-test.csv')
    X_np, y_np = load_wine_test_csv(csv_path)
    X_t = torch.from_numpy(X_np)

    models_to_export = [
        ('best_ModelC.pth', 'wine_best_ModelC.bin', 'wine_test_ref_ModelC.bin'),
        ('best_ModelD.pth', 'wine_best_ModelD.bin', 'wine_test_ref_ModelD.bin'),
        ('wine_quality_model_0.1.0.pth', 'wine_model_0_1_0.bin', 'wine_test_ref_0_1_0.bin'),
    ]

    for pth_name, bin_name, ref_name in models_to_export:
        pth_path = os.path.join(assets_dir, 'models', pth_name)
        if not os.path.exists(pth_path):
            continue
        model = WineQualityClassifier()
        state = torch.load(pth_path, map_location='cpu', weights_only=False)
        model.load_state_dict(state)
        model.eval()

        with torch.no_grad():
            probs = model(X_t).numpy().astype(np.float32)

        W0, b0 = fold_linear_bn(model.layers[0], model.layers[1])
        W1, b1 = fold_linear_bn(model.layers[4], model.layers[5])
        W2 = model.layers[8].weight.detach().float().numpy()
        b2 = model.layers[8].bias.detach().float().numpy()

        bin_out = os.path.join(base_dir, 'models', bin_name)
        export_nnbw([
            (W0, b0, ACT_LEAKY_RELU, 0.01),
            (W1, b1, ACT_LEAKY_RELU, 0.01),
            (W2, b2, ACT_SOFTMAX, 0.0),
        ], bin_out)

        ref_out = os.path.join(base_dir, 'benchmarks', '04_wine_inference', ref_name)
        with open(ref_out, 'wb') as f:
            f.write(struct.pack('<3I', X_np.shape[0], X_np.shape[1], NUM_CLASSES))
            np.ascontiguousarray(X_np, dtype=np.float32).tofile(f)
            np.ascontiguousarray(y_np, dtype=np.int32).tofile(f)
            np.ascontiguousarray(probs, dtype=np.float32).tofile(f)

        preds = np.argmax(probs, axis=1)
        exact_acc = np.mean(preds == y_np) * 100.0
        bin_acc = np.mean((preds >= 5) == (y_np >= 5)) * 100.0
        print(f"Exported {bin_name} & {ref_name} | N={X_np.shape[0]} | PyTorch Exact Acc={exact_acc:.2f}% | Binary (>=5, QUALITY_THRESHOLD=5) Acc={bin_acc:.2f}%")


if __name__ == '__main__':
    main()
