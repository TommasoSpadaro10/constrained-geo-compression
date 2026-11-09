#include "neuron.hpp"
#include <iostream>
#include <stdexcept>
#include <cmath>

namespace nn {

std::string to_string(Activation act) {
    switch (act) {
        case Activation::Sigmoid:   return "Sigmoid";
        case Activation::ReLU:      return "ReLU";
        case Activation::LeakyReLU: return "LeakyReLU";
        case Activation::Tanh:      return "Tanh";
        case Activation::GELU:      return "GELU";
        case Activation::Linear:    return "Linear";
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
    float std_dev = std::sqrt(2.0f / static_cast<float>(weights_.size()));
    std::normal_distribution<float> dist(0.0f, std_dev);
    for (auto& w : weights_) {
        w = dist(rng);
    }
    bias_ = 0.01f;
}

Layer::Layer(size_t in_features, size_t out_features, Activation act)
    : in_features_(in_features), out_features_(out_features), act_(act) {
    neurons_.reserve(out_features);
    for (size_t i = 0; i < out_features; ++i) {
        neurons_.emplace_back(in_features, act);
    }
}

std::vector<float> Layer::forward(std::span<const float> inputs) const {
    if (inputs.size() != in_features_) {
        throw std::invalid_argument("Layer::forward: input size mismatch.");
    }
    std::vector<float> outputs(out_features_);
    for (size_t i = 0; i < out_features_; ++i) {
        outputs[i] = neurons_[i].forward(inputs);
    }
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
}

void NeuralNetwork::add_layer(size_t in_features, size_t out_features, Activation act) {
    if (!layers_.empty() && layers_.back().output_features() != in_features) {
        throw std::invalid_argument("Incompatible layer dimensions: previous output != current input.");
    }
    Layer layer(in_features, out_features, act);
    layer.initialize_weights(static_cast<unsigned int>(layers_.size() + 100));
    layers_.push_back(std::move(layer));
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
                  << ") | Attivazione: " << to_string(l.neurons()[0].activation())
                  << " | Parametri: " << layer_params << "\n";
    }
    std::cout << "--------------------------------------------------------\n";
    std::cout << "Totale Parametri Rete: " << total_params << "\n";
    std::cout << "Kernel Matematici: C11 (SIMD-Friendly dot_product + activations)\n";
    std::cout << "Motore di Astrazione: C++20 modern (std::span, RAII)\n";
    std::cout << "========================================================\n";
}

} // namespace nn
