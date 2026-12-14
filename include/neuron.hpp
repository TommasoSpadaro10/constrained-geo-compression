#pragma once
#include <vector>
#include <string>
#include <span>
#include <memory>
#include <random>
#include "activation_kernels.h"
#include "memory_arena.hpp"

namespace nn {

enum class Activation {
    Sigmoid,
    ReLU,
    LeakyReLU,
    Tanh,
    GELU,
    Linear,
    Softmax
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
    [[nodiscard]] float alpha() const noexcept { return alpha_; }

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
    void forward_into(std::span<const float> inputs, std::span<float> outputs) const;
    void forward_batch_into(std::span<const float> inputs, std::span<float> outputs, size_t batch) const;

    [[nodiscard]] size_t input_features() const noexcept { return in_features_; }
    [[nodiscard]] size_t output_features() const noexcept { return out_features_; }
    [[nodiscard]] Activation activation() const noexcept { return act_; }
    [[nodiscard]] const std::vector<Neuron>& neurons() const noexcept { return neurons_; }
    std::vector<Neuron>& neurons() noexcept {
        packed_dirty_ = true;
        return neurons_;
    }

    void initialize_weights(unsigned int seed = 42);
    void set_packed_weights(std::span<const float> weights, std::span<const float> biases);
    void sync_packed_weights() const;

private:
    size_t in_features_;
    size_t out_features_;
    Activation act_;
    std::vector<Neuron> neurons_;
    mutable std::vector<float> flat_weights_;
    mutable std::vector<float> flat_biases_;
    mutable bool packed_dirty_{false};
};

class NeuralNetwork {
public:
    NeuralNetwork() = default;

    void add_layer(size_t in_features, size_t out_features, Activation act = Activation::ReLU, float alpha = 0.01f);
    void add_layer_with_weights(
        size_t in_features,
        size_t out_features,
        Activation act,
        float alpha,
        std::span<const float> weights,
        std::span<const float> biases);
    static NeuralNetwork load_nnbw(const std::string& filepath);
    std::vector<float> predict(std::span<const float> inputs) const;
    void predict_into(std::span<const float> inputs, std::span<float> outputs, MemoryArena& arena) const;
    void predict_batch_into(std::span<const float> inputs, std::span<float> outputs, size_t batch, MemoryArena& arena) const;

    void print_summary() const;
    [[nodiscard]] const std::vector<Layer>& layers() const noexcept { return layers_; }

private:
    std::vector<Layer> layers_;
};

} // namespace nn
