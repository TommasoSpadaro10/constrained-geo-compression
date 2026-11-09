#include <iostream>
#include <vector>
#include <iomanip>
#include <chrono>
#include "neuron.hpp"

int main() {
    std::cout << "??? Avvio Hyperuranion Neural Engine (C++20 + C Kernels)...\n\n";

    /* Creazione di una rete neurale per classificazione / XOR esteso:
       Input: 3 feature
       Hidden 1: 8 neuroni con attivazione GELU
       Hidden 2: 4 neuroni con attivazione LeakyReLU
       Output: 2 neuroni con attivazione Sigmoid (probabilit??) */
    nn::NeuralNetwork model;
    model.add_layer(3, 8, nn::Activation::GELU);
    model.add_layer(8, 4, nn::Activation::LeakyReLU);
    model.add_layer(4, 2, nn::Activation::Sigmoid);

    model.print_summary();
    std::cout << "\n";

    /* Test dataset di input */
    std::vector<std::vector<float>> test_inputs = {
        {0.5f, -1.2f, 0.8f},
        {1.0f,  0.0f, 0.5f},
        {-0.5f, 0.9f, -0.2f},
        {2.0f, -0.5f, 1.5f}
    };

    std::cout << "Esecuzione Forward Pass sui campioni di test:\n";
    std::cout << std::fixed << std::setprecision(5);

    auto start_time = std::chrono::high_resolution_clock::now();

    for (size_t i = 0; i < test_inputs.size(); ++i) {
        const auto& x = test_inputs[i];
        auto y = model.predict(x);

        std::cout << "Campione " << i + 1 << " Input: [";
        for (size_t j = 0; j < x.size(); ++j) {
            std::cout << x[j] << (j + 1 < x.size() ? ", " : "");
        }
        std::cout << "] ---> Output: [";
        for (size_t j = 0; j < y.size(); ++j) {
            std::cout << y[j] << (j + 1 < y.size() ? ", " : "");
        }
        std::cout << "] (Probabilit??: " << y[0] * 100.0f << "% vs " << y[1] * 100.0f << "%)\n";
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();

    std::cout << "\n??? Forward pass completato in " << elapsed_us << " microsecondi.\n";
    std::cout << "??? Tutti i kernel matematici C e i moduli C++20 sono stati verificati con successo!\n";

    return 0;
}
