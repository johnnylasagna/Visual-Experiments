#pragma once

#include "types.hpp"
#include "activations.hpp"
#include "random_generator.hpp"

#include <iostream>
#include <fstream>
#include <sstream>

namespace ImagePlayground {

// 0.01 for crayon
// 0.1 for exact reconstruction
// 0.01 for ipad wallpaper
// 0.001 for abstract wallpaper generator

struct LayerConfig {
	size_t size;
	Activation activation;
	Activation gradient;
};

class Layer {

  public:
	Layer(size_t input_dimension, size_t output_dimension, const std::function<Value(void)> &generator, Activation activation,
	      Activation gradient, double learning_rate)
	    : input_dimension_(input_dimension), output_dimension_(output_dimension), activation_(activation), gradient_(gradient),
	      learningRate_(learning_rate) {

		intermediate_.resize(output_dimension_);
		output_.resize(output_dimension);
		delta_.resize(input_dimension);
		d_z_.resize(output_dimension);
		bias_.resize(output_dimension);

		weights_.resize(output_dimension * input_dimension);

		for (size_t i = 0; i < output_dimension; ++i) {
			bias_[i] = generator();
		}

		for (size_t i = 0; i < weights_.size(); ++i) {
			weights_[i] = generator();
		}
	}

	void forward(const Vector &input) {
		input_ = input;

		for (size_t j = 0; j < output_dimension_; ++j) {
			intermediate_[j] = 0;
			for (size_t i = 0; i < input_dimension_; ++i) {
				intermediate_[j] += input[i] * weights_[j * input_dimension_ + i];
			}
		}

		for (size_t i = 0; i < output_dimension_; ++i) {
			intermediate_[i] += bias_[i];
			output_[i] = activation_(intermediate_[i]);
		}
	}

	void backward(const Vector &delta) {

		for (size_t j = 0; j < output_dimension_; ++j) {
			d_z_[j] = delta[j] * gradient_(intermediate_[j]);
		}

		std::fill(delta_.begin(), delta_.end(), 0.0);

		for (size_t j = 0; j < output_dimension_; ++j) {
			for (size_t i = 0; i < input_dimension_; ++i) {
				delta_[i] += weights_[j * input_dimension_ + i] * d_z_[j];
			}
		}

		for (size_t j = 0; j < output_dimension_; ++j) {
			for (size_t i = 0; i < input_dimension_; ++i) {
				weights_[j * input_dimension_ + i] -= d_z_[j] * input_[i] * learningRate_;
			}

			bias_[j] -= d_z_[j] * learningRate_;
		}
	}

	size_t input_dimension_;
	size_t output_dimension_;

	Vector input_;
	Vector intermediate_;
	Vector output_;
	Vector delta_;

	Vector &getWeights() { return weights_; }

	Vector &getBias() { return bias_; }

	void setWeights(const Vector &weights) { weights_ = weights; }
	void setBias(const Vector &bias) { bias_ = bias; }

  private:
	Vector weights_;
	Vector bias_;
	Vector d_z_;
	Activation activation_;
	Activation gradient_;
	double learningRate_;
};

class MultiLayerPerceptron {
  public:
	MultiLayerPerceptron(size_t input_dimension, size_t output_dimension, double learning_rate)
	    : input_dimension_(input_dimension), output_dimension_(output_dimension), learning_rate_(learning_rate) {}

	void set_layers(const std::vector<LayerConfig> &hidden_layers, Activation output_act, Activation output_grad) {
		if (hidden_layers.empty()) {
			layers_.emplace_back(
			    input_dimension_, output_dimension_, [this] { return random_generator_.generate(); }, output_act, output_grad,
			    learning_rate_);
			return;
		}

		layers_.emplace_back(
		    input_dimension_, hidden_layers[0].size, [this] { return random_generator_.generate(); }, hidden_layers[0].activation,
		    hidden_layers[0].gradient, learning_rate_);

		for (size_t i = 1; i < hidden_layers.size(); ++i) {
			layers_.emplace_back(
			    hidden_layers[i - 1].size, hidden_layers[i].size, [this] { return random_generator_.generate(); },
			    hidden_layers[i].activation, hidden_layers[i].gradient, learning_rate_);
		}

		layers_.emplace_back(
		    hidden_layers.back().size, output_dimension_, [this] { return random_generator_.generate(); }, output_act, output_grad,
		    learning_rate_);
	}

	void set_layers_from_file(const std::string &path) {
		std::ifstream file(path);

		std::string line;

		std::vector<LayerConfig> hiddenLayers;
		Activation outputAct;
		Activation outputGrad;

		while (std::getline(file, line)) {
			std::stringstream ws(line);

			if (isdigit(line[0])) {
				std::string layerSizeString;
				ws >> layerSizeString;

				size_t layerSize = static_cast<size_t>(std::stoull(layerSizeString));

				std::string layerFunction;
				ws >> layerFunction;

				if (layerFunction == "sin") {
					hiddenLayers.push_back({layerSize, sin_act, sin_grad});
				} else if (layerFunction == "tanh") {
					hiddenLayers.push_back({layerSize, tanh_act, tanh_grad});
				} else if (layerFunction == "sigmoid") {
					hiddenLayers.push_back({layerSize, sigmoid_act, sigmoid_grad});
				} else if (layerFunction == "relu") {
					hiddenLayers.push_back({layerSize, relu_act, relu_grad});
				} else {
					throw std::runtime_error("Unknown activation function: " + layerFunction);
				}
			} else {
				std::string outputFunction;
				ws >> outputFunction;

				if (outputFunction == "sin") {
					outputAct = sin_act;
					outputGrad = sin_grad;
				} else if (outputFunction == "tanh") {
					outputAct = tanh_act;
					outputGrad = tanh_grad;
				} else if (outputFunction == "sigmoid") {
					outputAct = sigmoid_act;
					outputGrad = sigmoid_grad;
				} else if (outputFunction == "relu") {
					outputAct = relu_act;
					outputGrad = relu_grad;
				} else {
					throw std::runtime_error("Unknown activation function: " + outputFunction);
				}
			}
		}

		set_layers(hiddenLayers, outputAct, outputGrad);
	}

	void print_network() {
		std::cout << "Input: " << input_dimension_ << "\n";
		std::cout << "Hidden:";
		for (auto &layer : layers_) {
			std::cout << "\t[" << layer.input_dimension_ << " " << layer.output_dimension_ << "]\n";
		}
		std::cout << "Output: " << output_dimension_ << "\n";
	}

	void train(const Vector &input, const Vector &output) {
		if (layers_.empty()) {
			return;
		}

		layers_[0].forward(input);

		for (size_t i = 1; i < layers_.size(); i++) {
			layers_[i].forward(layers_[i - 1].output_);
		}

		Vector delta(output_dimension_);

		for (size_t i = 0; i < output_dimension_; ++i) {
			delta[i] = layers_.back().output_[i] - output[i];
		}

		layers_.back().backward(delta);

		int layers_size = layers_.size();

		for (int i = layers_size - 2; i >= 0; i--) {
			layers_[i].backward(layers_[i + 1].delta_);
		}
	}

	Vector predict(const Vector &input) {
		if (layers_.empty()) {
			return {};
		}

		layers_[0].forward(input);

		for (size_t i = 1; i < layers_.size(); i++) {
			layers_[i].forward(layers_[i - 1].output_);
		}

		return layers_.back().output_;
	}

	void save_parameters(std::ostream &out) {
		for (auto &layer : layers_) {
			Vector &weights = layer.getWeights();
			Vector &bias = layer.getBias();

			for (auto value : weights) {
				out << value << " ";
			}
			out << "\n";

			for (auto value : bias) {
				out << value << " ";
			}
			out << "\n";
		}
	}

	void save_parameters(const std::string &path) {
		std::ofstream file(path);

		if (!file.is_open()) {
			throw std::runtime_error("Could not open parameter file for writing.");
		}

		save_parameters(file);
	}

	void load_parameters(std::istream &in) {
		std::string line;

		for (auto &layer : layers_) {
			if (!std::getline(in, line))
				throw std::runtime_error("Unexpected EOF while reading weights.");

			std::stringstream ws(line);

			Vector weights;
			Value value;

			while (ws >> value)
				weights.push_back(value);

			if (weights.size() != layer.input_dimension_ * layer.output_dimension_)
				throw std::runtime_error("Incorrect number of weights.");

			layer.setWeights(weights);

			if (!std::getline(in, line))
				throw std::runtime_error("Unexpected EOF while reading bias.");

			std::stringstream bs(line);

			Vector bias;

			while (bs >> value)
				bias.push_back(value);

			if (bias.size() != layer.output_dimension_)
				throw std::runtime_error("Incorrect number of bias values.");

			layer.setBias(bias);
		}
	}

	void load_parameters(const std::string &path) {
		std::ifstream file(path);

		if (!file.is_open()) {
			throw std::runtime_error("Could not open parameter file.");
		}

		load_parameters(file);
	}

  private:
	size_t input_dimension_;
	size_t output_dimension_;
	double learning_rate_;
	std::vector<Layer> layers_;
	RandomGenerator random_generator_;
};

} // namespace ImagePlayground