#pragma once
#include <vector>
#include <string>
#include <span>
#include <memory>
#include <random>
#include "activation_kernels.h"

namespace nn {

enum class Activation {
    Sigmoid,
    ReLU,
    LeakyReLU,
    Tanh,
    GELU,
    Linear
};

std::string to_string(Activation act);

class Neuron {
public:
    Neuron(size_t input_dim, Activation act = Activation::ReLU, float alpha = 0.01f);

    float forward(std::span<const float> inputs) const;

    void set_weights(std::vector<float> weights) { weights_ = std::move(weights); }
    void set_bias(float bias) { bias_ = bias; }
    
    [[nodiscard]] const std::vector<float>& weights() const noexcept { return weights_; }
    [[nodiscard]] float bias() const noexcept { return bias_; }
    [[nodiscard]] Activation activation() const noexcept { return act_; }

    void init_xavier(std::mt19937& rng);
    void init_he(std::mt19937& rng);

private:
    std::vector<float> weights_;
    float bias_{0.0f};
    Activation act_{Activation::ReLU};
    float alpha_{0.01f};
};

class Layer {
public:
    Layer(size_t in_features, size_t out_features, Activation act = Activation::ReLU);

    std::vector<float> forward(std::span<const float> inputs) const;

    [[nodiscard]] size_t input_features() const noexcept { return in_features_; }
    [[nodiscard]] size_t output_features() const noexcept { return out_features_; }
    [[nodiscard]] const std::vector<Neuron>& neurons() const noexcept { return neurons_; }
    std::vector<Neuron>& neurons() noexcept { return neurons_; }

    void initialize_weights(unsigned int seed = 42);

private:
    size_t in_features_;
    size_t out_features_;
    Activation act_;
    std::vector<Neuron> neurons_;
};

class NeuralNetwork {
public:
    NeuralNetwork() = default;

    void add_layer(size_t in_features, size_t out_features, Activation act = Activation::ReLU);
    std::vector<float> predict(std::span<const float> inputs) const;

    void print_summary() const;
    [[nodiscard]] const std::vector<Layer>& layers() const noexcept { return layers_; }

private:
    std::vector<Layer> layers_;
};

} // namespace nn
