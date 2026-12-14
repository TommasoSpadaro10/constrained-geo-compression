#include "neuron.hpp"
#include "neural_inference_kernels.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace nn {

std::string to_string(Activation act) {
    switch (act) {
        case Activation::Sigmoid:   return "Sigmoid";
        case Activation::ReLU:      return "ReLU";
        case Activation::LeakyReLU: return "LeakyReLU";
        case Activation::Tanh:      return "Tanh";
        case Activation::GELU:      return "GELU";
        case Activation::Linear:    return "Linear";
        case Activation::Softmax:   return "Softmax";
    }
    return "Unknown";
}

Neuron::Neuron(size_t input_dim, Activation act, float alpha)
    : weights_(input_dim, 0.0f), bias_(0.0f), act_(act), alpha_(alpha) {}

float Neuron::forward(std::span<const float> inputs) const {
    if (inputs.size() != weights_.size()) {
        throw std::invalid_argument("Input dimension mismatch in Neuron::forward.");
    }
    
    /* Chiamata al kernel ottimizzato in C per il dot product */
    float z = dot_product_kernel(weights_.data(), inputs.data(), inputs.size()) + bias_;

    /* Chiamata ai kernel matematici di attivazione in C */
    switch (act_) {
        case Activation::Sigmoid:   return sigmoid_kernel(z);
        case Activation::ReLU:      return relu_kernel(z);
        case Activation::LeakyReLU: return leaky_relu_kernel(z, alpha_);
        case Activation::Tanh:      return tanh_kernel(z);
        case Activation::GELU:      return gelu_kernel(z);
        case Activation::Linear:    return z;
        case Activation::Softmax:   return 1.0f;
    }
    return z;
}

void Neuron::init_xavier(std::mt19937& rng) {
    float limit = std::sqrt(6.0f / static_cast<float>(weights_.size() + 1));
    std::uniform_real_distribution<float> dist(-limit, limit);
    for (auto& w : weights_) {
        w = dist(rng);
    }
    bias_ = 0.0f;
}

void Neuron::init_he(std::mt19937& rng) {
    float std_dev = (weights_.empty()) ? 0.0f : std::sqrt(2.0f / static_cast<float>(weights_.size()));
    std::normal_distribution<float> dist(0.0f, std_dev);
    for (auto& w : weights_) {
        w = dist(rng);
    }
    bias_ = 0.01f;
}

Layer::Layer(size_t in_features, size_t out_features, Activation act)
    : in_features_(in_features),
      out_features_(out_features),
      act_(act),
      flat_weights_(out_features * in_features, 0.0f),
      flat_biases_(out_features, 0.0f),
      packed_dirty_(false)
{
    neurons_.reserve(out_features);
    for (size_t i = 0; i < out_features; ++i) {
        neurons_.emplace_back(in_features, act);
    }
}

void Layer::sync_packed_weights() const {
    if (neurons_.size() != out_features_) {
        throw std::invalid_argument("Layer::sync_packed_weights: neuron count mismatch.");
    }
    for (size_t i = 0; i < out_features_; ++i) {
        const auto& w = neurons_[i].weights();
        if (w.size() != in_features_) {
            throw std::invalid_argument("Layer::sync_packed_weights: neuron weight dimension mismatch.");
        }
        if (in_features_ > 0) {
            std::memcpy(flat_weights_.data() + i * in_features_, w.data(), in_features_ * sizeof(float));
        }
        flat_biases_[i] = neurons_[i].bias();
    }
    packed_dirty_ = false;
}

void Layer::forward_into(std::span<const float> inputs, std::span<float> outputs) const {
    if (inputs.size() != in_features_ || outputs.size() != out_features_) {
        throw std::invalid_argument("Layer::forward_into: input/output size mismatch.");
    }
    if (out_features_ == 0) {
        return;
    }
    if (in_features_ > 0 && inputs.data() == outputs.data()) {
        throw std::invalid_argument("Layer::forward_into: inputs and outputs spans must not alias.");
    }
    if (packed_dirty_) {
        sync_packed_weights();
    }

    linear_forward_avx2(
        inputs.data(),
        flat_weights_.data(),
        flat_biases_.data(),
        outputs.data(),
        in_features_,
        out_features_);

    switch (act_) {
        case Activation::Sigmoid:
            sigmoid_array_kernel(outputs.data(), outputs.data(), out_features_);
            break;
        case Activation::ReLU:
            relu_array_kernel(outputs.data(), outputs.data(), out_features_);
            break;
        case Activation::LeakyReLU: {
            const float alpha = neurons_.empty() ? 0.01f : neurons_[0].alpha();
            leaky_relu_array_kernel(outputs.data(), outputs.data(), out_features_, alpha);
            break;
        }
        case Activation::Tanh:
            tanh_array_kernel(outputs.data(), outputs.data(), out_features_);
            break;
        case Activation::GELU:
            gelu_array_kernel(outputs.data(), outputs.data(), out_features_);
            break;
        case Activation::Softmax:
            softmax_array_kernel(outputs.data(), outputs.data(), out_features_);
            break;
        case Activation::Linear:
            break;
    }
}

std::vector<float> Layer::forward(std::span<const float> inputs) const {
    if (inputs.size() != in_features_) {
        throw std::invalid_argument("Layer::forward: input size mismatch.");
    }
    std::vector<float> outputs(out_features_);
    forward_into(inputs, outputs);
    return outputs;
}

void Layer::initialize_weights(unsigned int seed) {
    std::mt19937 rng(seed);
    for (auto& n : neurons_) {
        if (act_ == Activation::ReLU || act_ == Activation::LeakyReLU || act_ == Activation::GELU) {
            n.init_he(rng);
        } else {
            n.init_xavier(rng);
        }
    }
    sync_packed_weights();
}

void NeuralNetwork::add_layer(size_t in_features, size_t out_features, Activation act) {
    if (!layers_.empty() && layers_.back().output_features() != in_features) {
        throw std::invalid_argument("Incompatible layer dimensions: previous output != current input.");
    }
    Layer layer(in_features, out_features, act);
    layer.initialize_weights(static_cast<unsigned int>(layers_.size() + 100));
    layers_.push_back(std::move(layer));
}

void NeuralNetwork::predict_into(
    std::span<const float> inputs,
    std::span<float> outputs,
    MemoryArena& arena) const
{
    if (layers_.empty()) {
        if (outputs.size() != inputs.size()) {
            throw std::invalid_argument("NeuralNetwork::predict_into: dimension mismatch on empty network.");
        }
        if (!inputs.empty() && inputs.data() != outputs.data()) {
            std::memcpy(outputs.data(), inputs.data(), inputs.size() * sizeof(float));
        }
        return;
    }

    if (inputs.size() != layers_.front().input_features() ||
        outputs.size() != layers_.back().output_features()) {
        throw std::invalid_argument("NeuralNetwork::predict_into: input/output dimension mismatch.");
    }

    if (layers_.size() == 1) {
        if (inputs.data() != outputs.data()) {
            layers_[0].forward_into(inputs, outputs);
            return;
        }
        ArenaScope scope(arena);
        auto tmp_in = arena.allocate_span<float>(inputs.size(), 64);
        if (!inputs.empty()) {
            std::memcpy(tmp_in.data(), inputs.data(), inputs.size() * sizeof(float));
        }
        layers_[0].forward_into(tmp_in, outputs);
        return;
    }

    ArenaScope scope(arena);
    size_t max_width = 0;
    for (const auto& layer : layers_) {
        max_width = std::max(max_width, std::max(layer.input_features(), layer.output_features()));
    }

    auto buf_a = arena.allocate_span<float>(max_width, 64);
    auto buf_b = arena.allocate_span<float>(max_width, 64);

    layers_[0].forward_into(inputs, buf_a.subspan(0, layers_[0].output_features()));

    const size_t num_layers = layers_.size();
    for (size_t idx = 1; idx + 1 < num_layers; ++idx) {
        auto src = ((idx & 1u) == 1u)
            ? buf_a.subspan(0, layers_[idx].input_features())
            : buf_b.subspan(0, layers_[idx].input_features());
        auto dst = ((idx & 1u) == 1u)
            ? buf_b.subspan(0, layers_[idx].output_features())
            : buf_a.subspan(0, layers_[idx].output_features());
        layers_[idx].forward_into(src, dst);
    }

    const size_t last_idx = num_layers - 1;
    auto last_src = ((last_idx & 1u) == 1u)
        ? buf_a.subspan(0, layers_[last_idx].input_features())
        : buf_b.subspan(0, layers_[last_idx].input_features());
    layers_[last_idx].forward_into(last_src, outputs);
}

std::vector<float> NeuralNetwork::predict(std::span<const float> inputs) const {
    if (layers_.empty()) {
        return std::vector<float>(inputs.begin(), inputs.end());
    }
    std::vector<float> current(inputs.begin(), inputs.end());
    for (const auto& layer : layers_) {
        current = layer.forward(current);
    }
    return current;
}

void NeuralNetwork::print_summary() const {
    std::cout << "========================================================\n";
    std::cout << "         HYPERURANION NEURAL NETWORK ARCHITECTURE       \n";
    std::cout << "========================================================\n";
    size_t total_params = 0;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto& l = layers_[i];
        size_t weights_count = l.input_features() * l.output_features();
        size_t bias_count = l.output_features();
        size_t layer_params = weights_count + bias_count;
        total_params += layer_params;

        std::cout << "Layer [" << i + 1 << "] Dense: (" 
                  << l.input_features() << " -> " << l.output_features() 
                  << ") | Attivazione: " << to_string(l.activation())
                  << " | Parametri: " << layer_params << "\n";
    }
    std::cout << "--------------------------------------------------------\n";
    std::cout << "Totale Parametri Rete: " << total_params << "\n";
    std::cout << "Kernel Matematici: C11 (SIMD-Friendly linear_forward_avx2 + activations)\n";
    std::cout << "Motore di Astrazione: C++20 modern (std::span, MemoryArena RAII)\n";
    std::cout << "========================================================\n";
}

} // namespace nn
