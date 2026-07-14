#pragma once

#include "types.hpp"
#include "mlp.hpp"

#include <vector>
#include <algorithm>
#include <cmath>

#include <raylib.h>

#include <thread>
#include <mutex>
#include <atomic>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb/stb_image_write.h>

namespace ImagePlayground {

// inline constexpr double PI = 3.14159265358979323846;

void sharpen(const unsigned char *input, unsigned char *output, int width, int height, int channels) {
	const int kernel[3][3] = {{0, -1, 0}, {-1, 5, -1}, {0, -1, 0}};

	std::copy(input, input + width * height * channels, output);

	for (int y = 1; y < height - 1; y++) {
		for (int x = 1; x < width - 1; x++) {
			for (int c = 0; c < channels; c++) {
				int sum = 0;
				for (int ky = -1; ky <= 1; ky++) {
					for (int kx = -1; kx <= 1; kx++) {
						int pixel = input[((y + ky) * width + (x + kx)) * channels + c];
						sum += pixel * kernel[ky + 1][kx + 1];
					}
				}
				output[(y * width + x) * channels + c] = static_cast<unsigned char>(std::clamp(sum, 0, 255));
			}
		}
	}
}

int calculateInputDimension(int fourierL) { return (fourierL > 0) ? (2 + 4 * fourierL) : 2; }

Vector positionalEncode(double x, double y, int num_frequencies) {
	if (num_frequencies <= 0) {
		return {x, y};
	}

	Vector enc;

	enc.reserve(2 + 4 * num_frequencies);

	enc.push_back(x);
	enc.push_back(y);

	double freq = 1.0;
	for (int i = 0; i < num_frequencies; i++) {
		enc.push_back(std::sin(freq * PI * x));
		enc.push_back(std::cos(freq * PI * x));
		enc.push_back(std::sin(freq * PI * y));
		enc.push_back(std::cos(freq * PI * y));
		freq *= 2.0;
	}

	return enc;
}

TrainingData createTrainingData(int width, int height, int fourierL, unsigned char *img) {
	TrainingData trainingData(width * height);

	for (int y = 0; y < height; y++) {
		for (int x = 0; x < width; x++) {
			double nx = static_cast<double>(x) / width;
			double ny = static_cast<double>(y) / height;
			int idx = (y * width + x) * 3;

			trainingData[y * width + x] = {ImagePlayground::positionalEncode(nx, ny, fourierL),
			                               {img[idx + 0] / 255.0, img[idx + 1] / 255.0, img[idx + 2] / 255.0}};
		}
	}

	return trainingData;
}

ModelData createModelData(int height, int width, int fourierL, unsigned char *img) {
	ModelData modelData((width * height));

	for (int y = 0; y < height; y++) {
		for (int x = 0; x < width; x++) {
			double nx = static_cast<double>(x) / width;
			double ny = static_cast<double>(y) / height;
			int idx = (y * width + x) * 3;

			modelData[y * width + x] = {
			    {x, y}, {positionalEncode(nx, ny, fourierL), {img[idx + 0] / 255.0, img[idx + 1] / 255.0, img[idx + 2] / 255.0}}};
		}
	}

	return modelData;
}

void model(bool shuffle, ModelData &modelData, std::mt19937 &g, MultiLayerPerceptron &network, int width, int height,
           std::vector<Color> &frameBuffer, std::mutex &frameBufferMutex, std::atomic<bool> &dirty) {
	if (shuffle) {
		std::shuffle(modelData.begin(), modelData.end(), g);
	}

	for (const auto &data : modelData) {

		auto &coords = data.first;
		auto &pixel = data.second;

		network.train(pixel.input, pixel.target);
	}

	for (const auto &data : modelData) {

		auto &coords = data.first;
		auto &pixel = data.second;

		auto pred = network.predict(pixel.input);

		Color color = {static_cast<unsigned char>(std::clamp(pred[0], 0.0, 1.0) * 255.0),
		               static_cast<unsigned char>(std::clamp(pred[1], 0.0, 1.0) * 255.0),
		               static_cast<unsigned char>(std::clamp(pred[2], 0.0, 1.0) * 255.0), 255};

		int px = coords[0];
		int py = coords[1];

		{
			std::lock_guard<std::mutex> lock(frameBufferMutex);
			frameBuffer[py * width + px] = color;
		}

		dirty = true;
	}
}

void modelLive(bool shuffle, ModelData &modelData, std::mt19937 &g, MultiLayerPerceptron &network, int width, int height,
               std::vector<Color> &frameBuffer, std::mutex &frameBufferMutex, std::atomic<bool> &dirty) {
	while (true) {
		model(shuffle, modelData, g, network, width, height, frameBuffer, frameBufferMutex, dirty);
	}
}

void modelEpochs(bool shuffle, ModelData &modelData, std::mt19937 &g, MultiLayerPerceptron &network, int width, int height,
                 std::vector<Color> &frameBuffer, std::mutex &frameBufferMutex, std::atomic<bool> &dirty, int epochs) {
	while (epochs--) {
		model(shuffle, modelData, g, network, width, height, frameBuffer, frameBufferMutex, dirty);
	}
}

void generate(int height, int width, const ImagePlayground::ModelData &modelData, MultiLayerPerceptron &network,
              std::vector<Color> &frameBuffer, std::mutex &frameBufferMutex, std::atomic<bool> &dirty) {

	std::vector<Color> temp(frameBuffer.size(), BLACK);

	for (const auto &[coords, pixel] : modelData) {
		auto pred = network.predict(pixel.input);

		Color color = {static_cast<unsigned char>(std::clamp(pred[0], 0.0, 1.0) * 255.0),
		               static_cast<unsigned char>(std::clamp(pred[1], 0.0, 1.0) * 255.0),
		               static_cast<unsigned char>(std::clamp(pred[2], 0.0, 1.0) * 255.0), 255};

		int px = coords[0];
		int py = coords[1];

		temp[py * width + px] = color;
	}

	{
		std::lock_guard lock(frameBufferMutex);
		frameBuffer.swap(temp);
	}

	dirty = true;
}

void saveOutput(std::string &outDir, int e, int width, int height, std::vector<unsigned char> &outputImg) {
	std::string separator = (outDir.back() == '/' || outDir.back() == '\\') ? "" : "/";
	std::string filename = outDir + separator + "output_epoch_" + std::to_string(e + 1) + ".png";

	stbi_write_png(filename.c_str(), width, height, 3, outputImg.data(), width * 3);
	std::cout << "Saved " << filename << "\n";
}

double modelWithLoss(int width, int height, std::mt19937 &g, MultiLayerPerceptron &network, TrainingData &trainingData,
                     TrainingData &evaluationData, bool shuffle, std::vector<unsigned char> &outputImg) {
	if (shuffle) {
		std::shuffle(trainingData.begin(), trainingData.end(), g);
	}

	for (const auto &pixel : trainingData) {
		network.train(pixel.input, pixel.target);
	}

	double loss = 0.0;
	const size_t pixel_count = static_cast<size_t>(width) * height;

	for (int y = 0; y < height; y++) {
		for (int x = 0; x < width; x++) {
			const auto &pixel = evaluationData[y * width + x];

			ImagePlayground::Vector pred = network.predict(pixel.input);

			double dr = pred[0] - pixel.target[0];
			double dg = pred[1] - pixel.target[1];
			double db = pred[2] - pixel.target[2];
			loss += dr * dr + dg * dg + db * db;

			int idx = (y * width + x) * 3;
			outputImg[idx + 0] = static_cast<unsigned char>(std::clamp(pred[0] * 255.0, 0.0, 255.0));
			outputImg[idx + 1] = static_cast<unsigned char>(std::clamp(pred[1] * 255.0, 0.0, 255.0));
			outputImg[idx + 2] = static_cast<unsigned char>(std::clamp(pred[2] * 255.0, 0.0, 255.0));
		}
	}

	loss /= (pixel_count * 3.0);

	return loss;
}

} // namespace ImagePlayground